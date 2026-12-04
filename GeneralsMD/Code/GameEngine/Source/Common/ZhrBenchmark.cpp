/*
**	ZeroHourReloaded — Deterministic Giant Battle Replay Benchmark Controller
*/

#include "PreRTS.h"	// Must go first in every GameEngine cpp file

#include "Common/ZhrBenchmark.h"

#include "Common/FramePacer.h"
#include "Common/GameEngine.h"
#include "Common/GlobalData.h"
#include "Common/KindOf.h"
#include "Common/MessageStream.h"
#include "Common/ObjectStatusTypes.h"
#include "Common/Player.h"
#include "Common/PlayerList.h"
#include "Common/PlayerTemplate.h"
#include "Common/RandomValue.h"
#include "Common/Recorder.h"
#include "Common/ThingTemplate.h"
#include "GameClient/Display.h"
#include "GameClient/GUICallbacks.h"
#include "GameClient/MapUtil.h"
#include "GameClient/ParticleSys.h"
#include "GameClient/View.h"
#include "GameLogic/GameLogic.h"
#include "GameLogic/Module/BodyModule.h"
#include "GameLogic/Object.h"
#include "GameLogic/TerrainLogic.h"
#include "GameNetwork/GameInfo.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using SteadyClock = std::chrono::steady_clock;

enum CameraMode
{
	CAM_REPLAY = 0,
	CAM_FIXED,
	CAM_ORBIT,
};

struct TickSample
{
	UnsignedInt frame = 0;
	double logicMs = 0.0;
	UnsignedInt activeUnits = 0;
	UnsignedInt totalObjects = 0;
	UnsignedInt worldParticles = 0;
};

struct FrameSample
{
	UnsignedInt renderIdx = 0;
	UnsignedInt logicFrame = 0;
	double wallMs = 0.0;
	double renderCpuMs = 0.0;
	double logicCpuMs = 0.0;
	double vkBeginMs = 0.0;
	double vkSubmitMs = 0.0;
	double vkPresentMs = -1.0;
	double gpuFrameMs = -1.0;
	UnsignedInt drawCalls = 0;
	UnsignedInt triangles = 0;
	UnsignedInt pipelineBinds = 0;
	UnsignedInt textureBinds = 0;
	UnsignedInt liveTextures = 0;
	UnsignedInt remasteredTextures = 0;
	UnsignedInt worldParticles = 0;
	UnsignedInt onscreenParticles = 0;
	UnsignedInt activeUnits = 0;
	float camX = 0.0f;
	float camY = 0.0f;
	float camZ = 0.0f;
	Bool isCaptureFrame = FALSE;
};

struct CrcRecord
{
	UnsignedInt frame = 0;
	UnsignedInt actual = 0;
	UnsignedInt expected = 0;
	Bool matched = TRUE;
};

struct DiscoverPoint
{
	UnsignedInt frame = 0;
	UnsignedInt totalObjects = 0;
	UnsignedInt combatUnits = 0;
	UnsignedInt structures = 0;
	UnsignedInt projectiles = 0;
	UnsignedInt firingUnits = 0;
	UnsignedInt damagedUnits = 0;
	float hotX = 0.0f;
	float hotY = 0.0f;
	float hotScore = 0.0f;
	UnsignedInt hotUnits = 0;
	UnsignedInt hotFiring = 0;
	UnsignedInt hotDamaged = 0;
	UnsignedInt hotPlayers = 0;
};

struct StatsSummary
{
	size_t count = 0;
	double mean = 0.0;
	double minVal = 0.0;
	double maxVal = 0.0;
	double p50 = 0.0;
	double p95 = 0.0;
	double p99 = 0.0;
	double low1PctMs = 0.0;
	size_t low1PctCount = 0;
	double low01PctMs = 0.0;
	size_t low01PctCount = 0;
};

struct BenchState
{
	Bool initialized = FALSE;
	ZhrBenchmark::Mode mode = ZhrBenchmark::MODE_NONE;
	std::string outDir;
	std::string replayPath;
	std::string runLabel;

	UnsignedInt startFrame = 0;
	UnsignedInt endFrame = 0;
	UnsignedInt warmupFrames = 60;
	Bool lockstepRender = FALSE;
	Bool hideHud = TRUE;
	Bool fixedShaderTime = TRUE;
	Bool strictCrc = FALSE;
	Bool captureShots = TRUE;
	UnsignedInt discoverWindowFrames = 450; // 15s default window

	// Record mode settings
	std::string recordMap = "twilight flame";
	std::string recordOutPath;
	UnsignedInt recordCash = 50000;
	UnsignedInt recordSeed = 133742;
	Bool recordLaunched = FALSE;

	// Camera settings
	CameraMode camMode = CAM_REPLAY;
	float camTargetX = 0.0f;
	float camTargetY = 0.0f;
	float camHeight = 420.0f;
	float camAngleDeg = 0.0f;
	float camPitchDeg = 37.5f;
	float camOrbitRadius = 260.0f;
	float camOrbitDegPerSec = 12.0f;

	// Runtime state
	Bool inFastForward = FALSE;
	Bool warmupEntered = FALSE;
	Bool measureStarted = FALSE;
	Bool finalized = FALSE;
	Bool hudHiddenApplied = FALSE;
	Bool shotMidDone = FALSE;
	Bool camAppliedOnce = FALSE;
	UnsignedInt lastCamLogicFrame = 0xFFFFFFFFu;

	SteadyClock::time_point measureStartTime{};
	SteadyClock::time_point measureEndTime{};
	SteadyClock::time_point lastRenderTime{};
	Bool hasLastRenderTime = FALSE;
	SteadyClock::time_point preDrawTime{};
	SteadyClock::time_point preLogicTime{};

	double accumLogicMsSinceLastRender = 0.0;
	UnsignedInt renderCounter = 0;
	UnsignedInt lastActiveUnitCount = 0;
	UnsignedInt lastTotalObjectCount = 0;
	UnsignedInt lastRecordedLogicFrame = 0xFFFFFFFFu;

	// Last known Vulkan metadata
	Display::VulkanFrameBenchmarkStats lastVkStats{};
	Bool hasVkStats = FALSE;
	std::string gpuDeviceName;

	// Buffers
	std::vector<TickSample> ticks;
	std::vector<FrameSample> frames;
	std::vector<CrcRecord> crcs;
	std::vector<DiscoverPoint> discoverPoints;
	UnsignedInt crcChecks = 0;
	UnsignedInt crcMismatches = 0;
	Int firstMismatchFrame = -1;
};

BenchState g_bench{};

double elapsedMs(SteadyClock::time_point a, SteadyClock::time_point b)
{
	return std::chrono::duration<double, std::milli>(b - a).count();
}

const char* envStr(const char* name)
{
	const char* v = std::getenv(name);
	return (v != nullptr && v[0] != '\0') ? v : nullptr;
}

UnsignedInt envUint(const char* name, UnsignedInt fallback)
{
	const char* v = envStr(name);
	if (!v) return fallback;
	char* end = nullptr;
	unsigned long parsed = std::strtoul(v, &end, 10);
	return (end != v) ? static_cast<UnsignedInt>(parsed) : fallback;
}

Bool envBool(const char* name, Bool fallback)
{
	const char* v = envStr(name);
	if (!v) return fallback;
	if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0)
		return TRUE;
	if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "no") == 0)
		return FALSE;
	return fallback;
}

std::string jsonEscape(const std::string& s)
{
	std::string out;
	out.reserve(s.size() + 8);
	for (char c : s)
	{
		switch (c)
		{
		case '"':  out += "\\\""; break;
		case '\\': out += "\\\\"; break;
		case '\n': out += "\\n"; break;
		case '\r': out += "\\r"; break;
		case '\t': out += "\\t"; break;
		default:   out.push_back(c); break;
		}
	}
	return out;
}

StatsSummary computeStats(std::vector<double> vals)
{
	StatsSummary s{};
	if (vals.empty())
		return s;

	std::sort(vals.begin(), vals.end());
	s.count = vals.size();
	s.minVal = vals.front();
	s.maxVal = vals.back();

	double sum = 0.0;
	for (double v : vals) sum += v;
	s.mean = sum / static_cast<double>(s.count);

	auto pct = [&](double p) -> double {
		const double idx = p * static_cast<double>(s.count - 1);
		const size_t lo = static_cast<size_t>(std::floor(idx));
		const size_t hi = static_cast<size_t>(std::ceil(idx));
		const double frac = idx - static_cast<double>(lo);
		return vals[lo] * (1.0 - frac) + vals[hi] * frac;
	};
	s.p50 = pct(0.50);
	s.p95 = pct(0.95);
	s.p99 = pct(0.99);

	// 1% low and 0.1% low: mean of the slowest ceil(N * frac) frame times
	s.low1PctCount = std::max<size_t>(1, static_cast<size_t>(std::ceil(static_cast<double>(s.count) * 0.01)));
	double slow1Sum = 0.0;
	for (size_t i = s.count - s.low1PctCount; i < s.count; ++i) slow1Sum += vals[i];
	s.low1PctMs = slow1Sum / static_cast<double>(s.low1PctCount);

	s.low01PctCount = std::max<size_t>(1, static_cast<size_t>(std::ceil(static_cast<double>(s.count) * 0.001)));
	double slow01Sum = 0.0;
	for (size_t i = s.count - s.low01PctCount; i < s.count; ++i) slow01Sum += vals[i];
	s.low01PctMs = slow01Sum / static_cast<double>(s.low01PctCount);

	return s;
}

void parseCameraSpec(const char* spec)
{
	if (!spec || spec[0] == '\0' || std::strcmp(spec, "replay") == 0)
	{
		g_bench.camMode = CAM_REPLAY;
		return;
	}

	if (std::strncmp(spec, "fixed:", 6) == 0)
	{
		g_bench.camMode = CAM_FIXED;
		float x = 0.0f, y = 0.0f, h = 420.0f, ang = 0.0f, pitch = 37.5f;
		const int n = std::sscanf(spec + 6, "%f,%f,%f,%f,%f", &x, &y, &h, &ang, &pitch);
		if (n >= 2)
		{
			g_bench.camTargetX = x;
			g_bench.camTargetY = y;
			if (n >= 3 && h > 40.0f) g_bench.camHeight = h;
			if (n >= 4) g_bench.camAngleDeg = ang;
			if (n >= 5 && pitch > 10.0f && pitch < 88.0f) g_bench.camPitchDeg = pitch;
		}
		return;
	}

	if (std::strncmp(spec, "orbit:", 6) == 0)
	{
		g_bench.camMode = CAM_ORBIT;
		float x = 0.0f, y = 0.0f, radius = 260.0f, h = 420.0f, pitch = 37.5f, dps = 12.0f;
		const int n = std::sscanf(spec + 6, "%f,%f,%f,%f,%f,%f", &x, &y, &radius, &h, &pitch, &dps);
		if (n >= 2)
		{
			g_bench.camTargetX = x;
			g_bench.camTargetY = y;
			if (n >= 3 && radius >= 0.0f) g_bench.camOrbitRadius = radius;
			if (n >= 4 && h > 40.0f) g_bench.camHeight = h;
			if (n >= 5 && pitch > 10.0f && pitch < 88.0f) g_bench.camPitchDeg = pitch;
			if (n >= 6) g_bench.camOrbitDegPerSec = dps;
		}
		return;
	}
}

void countLiveObjects(UnsignedInt& outCombatUnits, UnsignedInt& outTotalObjects)
{
	outCombatUnits = 0;
	outTotalObjects = 0;
	if (!TheGameLogic)
		return;

	for (Object* obj = TheGameLogic->getFirstObject(); obj != nullptr; obj = obj->getNextObject())
	{
		++outTotalObjects;
		if (obj->isEffectivelyDead())
			continue;
		const Player* owner = obj->getControllingPlayer();
		if (!owner || !owner->isPlayableSide())
			continue;
		if (obj->isKindOf(KINDOF_INFANTRY) || obj->isKindOf(KINDOF_VEHICLE) ||
		    obj->isKindOf(KINDOF_AIRCRAFT) || obj->isKindOf(KINDOF_STRUCTURE) ||
		    obj->isKindOf(KINDOF_PROJECTILE))
		{
			++outCombatUnits;
		}
	}
}

void applyBenchmarkCamera(UnsignedInt logicFrame)
{
	if (!TheTacticalView || g_bench.camMode == CAM_REPLAY)
		return;

	// Avoid calling set3DCameraLookAt() on every render frame when the camera pose hasn't changed,
	// because W3DView::setCameraTransform() invalidates screen-to-terrain caches and calls updateTerrain().
	// Still check if camera shake or view updates nudged the camera away from our pinned pose.
	static Coord3D s_lastAppliedCamPos = { 0.0f, 0.0f, 0.0f };
	if (g_bench.camMode == CAM_FIXED && g_bench.camAppliedOnce)
	{
		const Coord3D curPos = TheTacticalView->get3DCameraPosition();
		const float dx = curPos.x - s_lastAppliedCamPos.x;
		const float dy = curPos.y - s_lastAppliedCamPos.y;
		const float dz = curPos.z - s_lastAppliedCamPos.z;
		if (dx * dx + dy * dy + dz * dz < 0.01f)
			return;
	}
	if (g_bench.camMode == CAM_ORBIT && g_bench.camAppliedOnce && g_bench.lastCamLogicFrame == logicFrame)
	{
		const Coord3D curPos = TheTacticalView->get3DCameraPosition();
		const float dx = curPos.x - s_lastAppliedCamPos.x;
		const float dy = curPos.y - s_lastAppliedCamPos.y;
		const float dz = curPos.z - s_lastAppliedCamPos.z;
		if (dx * dx + dy * dy + dz * dz < 0.01f)
			return;
	}
	g_bench.camAppliedOnce = TRUE;
	g_bench.lastCamLogicFrame = logicFrame;

	constexpr float kPi = 3.14159265358979323846f;
	float targetX = g_bench.camTargetX;
	float targetY = g_bench.camTargetY;
	float yawDeg = g_bench.camAngleDeg;

	if (g_bench.camMode == CAM_ORBIT)
	{
		const float relSec = (logicFrame >= g_bench.startFrame)
			? static_cast<float>(logicFrame - g_bench.startFrame) / static_cast<float>(LOGICFRAMES_PER_SECOND)
			: 0.0f;
		yawDeg = g_bench.camAngleDeg + relSec * g_bench.camOrbitDegPerSec;
	}

	const float groundZ = TheTerrainLogic ? TheTerrainLogic->getGroundHeight(targetX, targetY) : 0.0f;
	const float pitchRad = g_bench.camPitchDeg * (kPi / 180.0f);
	const float yawRad = yawDeg * (kPi / 180.0f);

	const float horizDist = (g_bench.camMode == CAM_ORBIT && g_bench.camOrbitRadius > 1.0f)
		? g_bench.camOrbitRadius
		: (g_bench.camHeight / std::tan(pitchRad));

	Coord3D camPos;
	camPos.x = targetX - std::sin(yawRad) * horizDist;
	camPos.y = targetY - std::cos(yawRad) * horizDist;
	camPos.z = groundZ + g_bench.camHeight;

	Coord3D camDir;
	camDir.x = targetX - camPos.x;
	camDir.y = targetY - camPos.y;
	camDir.z = (groundZ + 8.0f) - camPos.z;
	const float len = std::sqrt(camDir.x * camDir.x + camDir.y * camDir.y + camDir.z * camDir.z);
	if (len > 1e-4f)
	{
		camDir.x /= len;
		camDir.y /= len;
		camDir.z /= len;
	}

	Coord3D lookTarget = { targetX, targetY, groundZ };
	TheTacticalView->setPosition(lookTarget);
	TheTacticalView->set3DCameraLookAt(camPos, camDir, 0.0f);
	s_lastAppliedCamPos = TheTacticalView->get3DCameraPosition();
}

void sampleDiscoverFrame(UnsignedInt frame)
{
	if (!TheGameLogic || !TheTerrainLogic)
		return;

	Region3D ext{};
	TheTerrainLogic->getExtent(&ext);
	const float minX = ext.lo.x;
	const float minY = ext.lo.y;
	const float spanX = std::max(1.0f, ext.hi.x - ext.lo.x);
	const float spanY = std::max(1.0f, ext.hi.y - ext.lo.y);

	constexpr int kGrid = 16;
	struct Cell
	{
		UnsignedInt units = 0;
		UnsignedInt structures = 0;
		UnsignedInt projectiles = 0;
		UnsignedInt firing = 0;
		UnsignedInt damaged = 0;
		UnsignedInt playerMask = 0;
		double sumX = 0.0;
		double sumY = 0.0;
		UnsignedInt weightCount = 0;
	};
	Cell grid[kGrid * kGrid];

	DiscoverPoint pt{};
	pt.frame = frame;

	for (Object* obj = TheGameLogic->getFirstObject(); obj != nullptr; obj = obj->getNextObject())
	{
		++pt.totalObjects;
		if (obj->isEffectivelyDead())
			continue;
		const Player* owner = obj->getControllingPlayer();
		if (!owner || !owner->isPlayableSide())
			continue;

		const Coord3D* pos = obj->getPosition();
		if (!pos)
			continue;

		const Bool isProj = obj->isKindOf(KINDOF_PROJECTILE);
		const Bool isStruct = obj->isKindOf(KINDOF_STRUCTURE);
		const Bool isUnit = obj->isKindOf(KINDOF_INFANTRY) || obj->isKindOf(KINDOF_VEHICLE) || obj->isKindOf(KINDOF_AIRCRAFT);
		if (!isProj && !isStruct && !isUnit)
			continue;

		if (isUnit) ++pt.combatUnits;
		if (isStruct) ++pt.structures;
		if (isProj) ++pt.projectiles;

		const Bool isFiring = obj->getStatusBits().test(OBJECT_STATUS_IS_FIRING_WEAPON) ||
			obj->getStatusBits().test(OBJECT_STATUS_IS_ATTACKING);
		Bool isDamaged = FALSE;
		if (const BodyModuleInterface* body = obj->getBodyModule())
		{
			if (const UnsignedInt* lastDmg = body->getLastDamageTimestamp())
			{
				if (frame >= *lastDmg && (frame - *lastDmg) <= 45u)
					isDamaged = TRUE;
			}
		}
		if (isFiring) ++pt.firingUnits;
		if (isDamaged) ++pt.damagedUnits;

		int gx = static_cast<int>(((pos->x - minX) / spanX) * kGrid);
		int gy = static_cast<int>(((pos->y - minY) / spanY) * kGrid);
		gx = std::clamp(gx, 0, kGrid - 1);
		gy = std::clamp(gy, 0, kGrid - 1);

		Cell& c = grid[gy * kGrid + gx];
		if (isUnit) ++c.units;
		if (isStruct) ++c.structures;
		if (isProj) ++c.projectiles;
		if (isFiring) ++c.firing;
		if (isDamaged) ++c.damaged;
		const Int pidx = owner->getPlayerIndex();
		if (pidx >= 0 && pidx < 32)
		{
			UnsignedInt bit = 1u;
			bit <<= static_cast<UnsignedInt>(pidx);
			c.playerMask |= bit;
		}

		const UnsignedInt w = (isDamaged ? 4u : 1u) + (isFiring ? 3u : 0u) + (isProj ? 3u : 0u);
		c.sumX += static_cast<double>(pos->x) * static_cast<double>(w);
		c.sumY += static_cast<double>(pos->y) * static_cast<double>(w);
		c.weightCount += w;
	}

	// Score every 3x3 neighborhood (~18% x 18% of map = realistic camera frustum footprint)
	float bestScore = -1.0f;
	for (int cy = 0; cy < kGrid; ++cy)
	{
		for (int cx = 0; cx < kGrid; ++cx)
		{
			UnsignedInt u = 0, st = 0, pr = 0, fi = 0, dm = 0, mask = 0, wc = 0;
			double sx = 0.0, sy = 0.0;
			for (int dy = -1; dy <= 1; ++dy)
			{
				const int ny = cy + dy;
				if (ny < 0 || ny >= kGrid) continue;
				for (int dx = -1; dx <= 1; ++dx)
				{
					const int nx = cx + dx;
					if (nx < 0 || nx >= kGrid) continue;
					const Cell& c = grid[ny * kGrid + nx];
					u += c.units;
					st += c.structures;
					pr += c.projectiles;
					fi += c.firing;
					dm += c.damaged;
					mask |= c.playerMask;
					sx += c.sumX;
					sy += c.sumY;
					wc += c.weightCount;
				}
			}

			UnsignedInt distinctPlayers = 0;
			for (UnsignedInt m = mask; m != 0; m &= (m - 1)) ++distinctPlayers;

			const float multiFactionBonus = (distinctPlayers >= 2u)
				? (1.0f + 0.35f * static_cast<float>(distinctPlayers - 1u))
				: 0.35f;
			const float score = multiFactionBonus * (
				static_cast<float>(u) * 1.5f +
				static_cast<float>(st) * 0.4f +
				static_cast<float>(pr) * 6.0f +
				static_cast<float>(fi) * 4.5f +
				static_cast<float>(dm) * 5.0f
			);

			if (score > bestScore)
			{
				bestScore = score;
				pt.hotScore = score;
				pt.hotUnits = u;
				pt.hotFiring = fi;
				pt.hotDamaged = dm;
				pt.hotPlayers = distinctPlayers;
				if (wc > 0)
				{
					pt.hotX = static_cast<float>(sx / static_cast<double>(wc));
					pt.hotY = static_cast<float>(sy / static_cast<double>(wc));
				}
				else
				{
					pt.hotX = minX + (static_cast<float>(cx) + 0.5f) / static_cast<float>(kGrid) * spanX;
					pt.hotY = minY + (static_cast<float>(cy) + 0.5f) / static_cast<float>(kGrid) * spanY;
				}
			}
		}
	}

	g_bench.discoverPoints.push_back(pt);
}

void writeDiscoveryJson()
{
	std::error_code ec;
	std::filesystem::create_directories(g_bench.outDir, ec);
	const std::string path = g_bench.outDir + "/discovery.json";
	FILE* fp = std::fopen(path.c_str(), "wb");
	if (!fp)
		return;

	const size_t winSamples = std::max<size_t>(1, g_bench.discoverWindowFrames / 30u);
	struct WindowCand
	{
		UnsignedInt startFrame = 0;
		UnsignedInt endFrame = 0;
		double avgScore = 0.0;
		double maxScore = 0.0;
		double avgCombatUnits = 0.0;
		double avgHotUnits = 0.0;
		double avgHotFiring = 0.0;
		double avgHotDamaged = 0.0;
		double avgHotX = 0.0;
		double avgHotY = 0.0;
	};

	std::vector<WindowCand> cands;
	if (g_bench.discoverPoints.size() >= winSamples)
	{
		for (size_t i = 0; i + winSamples <= g_bench.discoverPoints.size(); ++i)
		{
			if (g_bench.discoverPoints.back().frame > 5400u && g_bench.discoverPoints[i].frame < 1800u)
				continue;

			WindowCand w{};
			w.startFrame = g_bench.discoverPoints[i].frame;
			w.endFrame = w.startFrame + g_bench.discoverWindowFrames;
			double scoreSum = 0.0, wX = 0.0, wY = 0.0, wSum = 0.0;
			double cuSum = 0.0, huSum = 0.0, hfSum = 0.0, hdSum = 0.0;
			for (size_t k = 0; k < winSamples; ++k)
			{
				const DiscoverPoint& p = g_bench.discoverPoints[i + k];
				scoreSum += p.hotScore;
				if (p.hotScore > w.maxScore) w.maxScore = p.hotScore;
				cuSum += p.combatUnits;
				huSum += p.hotUnits;
				hfSum += p.hotFiring;
				hdSum += p.hotDamaged;
				const double wt = std::max<double>(1.0, p.hotScore);
				wX += p.hotX * wt;
				wY += p.hotY * wt;
				wSum += wt;
			}
			const double denom = static_cast<double>(winSamples);
			w.avgScore = scoreSum / denom;
			w.avgCombatUnits = cuSum / denom;
			w.avgHotUnits = huSum / denom;
			w.avgHotFiring = hfSum / denom;
			w.avgHotDamaged = hdSum / denom;
			w.avgHotX = (wSum > 0.0) ? (wX / wSum) : 0.0;
			w.avgHotY = (wSum > 0.0) ? (wY / wSum) : 0.0;
			cands.push_back(w);
		}
	}

	std::sort(cands.begin(), cands.end(), [](const WindowCand& a, const WindowCand& b) {
		if (a.avgScore != b.avgScore) return a.avgScore > b.avgScore;
		return a.startFrame < b.startFrame;
	});

	std::vector<WindowCand> topWindows;
	for (const WindowCand& c : cands)
	{
		bool overlaps = false;
		for (const WindowCand& chosen : topWindows)
		{
			if (!(c.endFrame <= chosen.startFrame || c.startFrame >= chosen.endFrame))
			{
				overlaps = true;
				break;
			}
		}
		if (!overlaps)
		{
			topWindows.push_back(c);
			if (topWindows.size() >= 5) break;
		}
	}

	const UnsignedInt totalFrames = g_bench.discoverPoints.empty() ? 0u : g_bench.discoverPoints.back().frame;
	std::fprintf(fp, "{\n");
	std::fprintf(fp, "  \"replay\": \"%s\",\n", jsonEscape(g_bench.replayPath).c_str());
	std::fprintf(fp, "  \"simulated_frames\": %u,\n", totalFrames);
	std::fprintf(fp, "  \"window_frames\": %u,\n", g_bench.discoverWindowFrames);
	std::fprintf(fp, "  \"crc_checks\": %u,\n", g_bench.crcChecks);
	std::fprintf(fp, "  \"crc_mismatches\": %u,\n", g_bench.crcMismatches);
	std::fprintf(fp, "  \"top_windows\": [\n");
	for (size_t i = 0; i < topWindows.size(); ++i)
	{
		const WindowCand& w = topWindows[i];
		std::fprintf(fp,
			"    {\"rank\": %zu, \"start_frame\": %u, \"end_frame\": %u, \"avg_score\": %.2f, \"max_score\": %.2f, "
			"\"avg_combat_units\": %.1f, \"avg_hot_units\": %.1f, \"avg_hot_firing\": %.1f, \"avg_hot_damaged\": %.1f, "
			"\"hot_x\": %.1f, \"hot_y\": %.1f, \"recommended_fixed_camera\": \"fixed:%.1f,%.1f,440,0,38\", "
			"\"recommended_orbit_camera\": \"orbit:%.1f,%.1f,260,420,38,14\"}%s\n",
			i + 1, w.startFrame, w.endFrame, w.avgScore, w.maxScore,
			w.avgCombatUnits, w.avgHotUnits, w.avgHotFiring, w.avgHotDamaged,
			w.avgHotX, w.avgHotY,
			w.avgHotX, w.avgHotY,
			w.avgHotX, w.avgHotY,
			(i + 1 < topWindows.size()) ? "," : "");
	}
	std::fprintf(fp, "  ],\n");
	std::fprintf(fp, "  \"timeline\": [\n");
	for (size_t i = 0; i < g_bench.discoverPoints.size(); ++i)
	{
		const DiscoverPoint& p = g_bench.discoverPoints[i];
		std::fprintf(fp,
			"    {\"frame\": %u, \"total_objects\": %u, \"combat_units\": %u, \"structures\": %u, \"projectiles\": %u, "
			"\"firing\": %u, \"damaged\": %u, \"hot_x\": %.1f, \"hot_y\": %.1f, \"hot_score\": %.1f, \"hot_players\": %u}%s\n",
			p.frame, p.totalObjects, p.combatUnits, p.structures, p.projectiles,
			p.firingUnits, p.damagedUnits, p.hotX, p.hotY, p.hotScore, p.hotPlayers,
			(i + 1 < g_bench.discoverPoints.size()) ? "," : "");
	}
	std::fprintf(fp, "  ]\n}\n");
	std::fclose(fp);

	if (!topWindows.empty())
	{
		const WindowCand& top = topWindows[0];
		std::printf("[ZHR-BENCH] Discover complete: %u frames, top battle window=[%u..%u) score=%.1f combat_units=%.1f hot=(%.1f,%.1f) crc_mismatches=%u/%u\n",
			totalFrames, top.startFrame, top.endFrame, top.avgScore, top.avgCombatUnits, top.avgHotX, top.avgHotY,
			g_bench.crcMismatches, g_bench.crcChecks);
		std::fflush(stdout);
	}
}

void writeReportsAndExit(Bool reachedEof)
{
	if (g_bench.finalized)
		return;
	g_bench.finalized = TRUE;

	if (TheDisplay && g_bench.fixedShaderTime)
		TheDisplay->setVulkanShaderTimeOverride(-1.0f);

	if (g_bench.mode == ZhrBenchmark::MODE_DISCOVER)
	{
		writeDiscoveryJson();
		std::_Exit(0);
	}

	if (g_bench.mode == ZhrBenchmark::MODE_RECORD)
	{
		if (TheRecorder && TheRecorder->getMode() == RECORDERMODETYPE_RECORD)
		{
			TheRecorder->stopRecording();
		}
		std::string srcPath;
		if (TheRecorder)
		{
			AsciiString full = TheRecorder->getReplayDir();
			full.concat(TheRecorder->getLastReplayFileName());
			full.concat(TheRecorder->getReplayExtention());
			srcPath = full.str();
		}
		int rc = 0;
		if (!srcPath.empty() && !g_bench.recordOutPath.empty())
		{
			std::error_code ec;
			std::filesystem::path dst(g_bench.recordOutPath);
			if (dst.has_parent_path())
				std::filesystem::create_directories(dst.parent_path(), ec);
			if (!std::filesystem::copy_file(srcPath, dst, std::filesystem::copy_options::overwrite_existing, ec))
			{
				std::printf("[ZHR-BENCH] ERROR: failed to copy recorded replay from '%s' to '%s': %s\n",
					srcPath.c_str(), g_bench.recordOutPath.c_str(), ec.message().c_str());
				rc = 1;
			}
			else
			{
				const auto sz = std::filesystem::file_size(dst, ec);
				std::printf("[ZHR-BENCH] Recorded giant battle replay: %s (%llu bytes, frames=%u, objects=%u, combat_units=%u)\n",
					g_bench.recordOutPath.c_str(), static_cast<unsigned long long>(sz),
					TheGameLogic ? TheGameLogic->getFrame() : 0u,
					g_bench.lastTotalObjectCount, g_bench.lastActiveUnitCount);
			}
		}
		std::fflush(stdout);
		std::_Exit(rc);
	}

	g_bench.measureEndTime = SteadyClock::now();
	std::error_code ec;
	std::filesystem::create_directories(g_bench.outDir, ec);

	// 1. Write ticks.csv
	{
		const std::string ticksPath = g_bench.outDir + "/ticks.csv";
		if (FILE* fp = std::fopen(ticksPath.c_str(), "wb"))
		{
			std::fprintf(fp, "logic_frame,logic_ms,active_units,total_objects,world_particles\n");
			for (const TickSample& t : g_bench.ticks)
			{
				std::fprintf(fp, "%u,%.4f,%u,%u,%u\n",
					t.frame, t.logicMs, t.activeUnits, t.totalObjects, t.worldParticles);
			}
			std::fclose(fp);
		}
	}

	// 2. Write frames.csv (render mode)
	if (g_bench.mode == ZhrBenchmark::MODE_RENDER)
	{
		const std::string framesPath = g_bench.outDir + "/frames.csv";
		if (FILE* fp = std::fopen(framesPath.c_str(), "wb"))
		{
			std::fprintf(fp,
				"render_idx,logic_frame,wall_ms,render_cpu_ms,logic_cpu_ms,vk_begin_ms,vk_submit_ms,vk_present_ms,"
				"gpu_ms,draw_calls,triangles,pipeline_binds,texture_binds,live_textures,remastered_textures,"
				"world_particles,onscreen_particles,active_units,cam_x,cam_y,cam_z,is_capture\n");
			for (const FrameSample& f : g_bench.frames)
			{
				std::fprintf(fp,
					"%u,%u,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%u,%u,%u,%u,%u,%u,%u,%u,%u,%.2f,%.2f,%.2f,%u\n",
					f.renderIdx, f.logicFrame, f.wallMs, f.renderCpuMs, f.logicCpuMs,
					f.vkBeginMs, f.vkSubmitMs, f.vkPresentMs, f.gpuFrameMs,
					f.drawCalls, f.triangles, f.pipelineBinds, f.textureBinds,
					f.liveTextures, f.remasteredTextures,
					f.worldParticles, f.onscreenParticles, f.activeUnits,
					f.camX, f.camY, f.camZ, f.isCaptureFrame ? 1u : 0u);
			}
			std::fclose(fp);
		}
	}

	// 3. Aggregate statistics
	std::vector<double> tickMsVals;
	tickMsVals.reserve(g_bench.ticks.size());
	double avgActiveUnits = 0.0, avgTotalObjects = 0.0;
	UnsignedInt maxActiveUnits = 0, maxTotalObjects = 0;
	for (const TickSample& t : g_bench.ticks)
	{
		tickMsVals.push_back(t.logicMs);
		avgActiveUnits += t.activeUnits;
		avgTotalObjects += t.totalObjects;
		if (t.activeUnits > maxActiveUnits) maxActiveUnits = t.activeUnits;
		if (t.totalObjects > maxTotalObjects) maxTotalObjects = t.totalObjects;
	}
	if (!g_bench.ticks.empty())
	{
		avgActiveUnits /= static_cast<double>(g_bench.ticks.size());
		avgTotalObjects /= static_cast<double>(g_bench.ticks.size());
	}
	const StatsSummary tickStats = computeStats(std::move(tickMsVals));

	std::vector<double> wallMsVals, renderCpuVals, gpuMsVals, vkBeginVals, vkSubmitVals;
	wallMsVals.reserve(g_bench.frames.size());
	renderCpuVals.reserve(g_bench.frames.size());
	gpuMsVals.reserve(g_bench.frames.size());
	vkBeginVals.reserve(g_bench.frames.size());
	vkSubmitVals.reserve(g_bench.frames.size());

	double sumWallMs = 0.0;
	double avgDraws = 0.0, avgTris = 0.0, avgPbinds = 0.0, avgTbinds = 0.0;
	double avgWorldPart = 0.0, avgOnscreenPart = 0.0;
	UnsignedInt maxDraws = 0, maxTris = 0, maxWorldPart = 0, maxOnscreenPart = 0;
	size_t timedFrames = 0;

	for (const FrameSample& f : g_bench.frames)
	{
		if (f.isCaptureFrame)
			continue;
		++timedFrames;
		if (f.wallMs > 0.0)
		{
			wallMsVals.push_back(f.wallMs);
			sumWallMs += f.wallMs;
		}
		renderCpuVals.push_back(f.renderCpuMs);
		vkBeginVals.push_back(f.vkBeginMs);
		vkSubmitVals.push_back(f.vkSubmitMs);
		if (f.gpuFrameMs >= 0.0)
			gpuMsVals.push_back(f.gpuFrameMs);

		avgDraws += f.drawCalls;
		avgTris += f.triangles;
		avgPbinds += f.pipelineBinds;
		avgTbinds += f.textureBinds;
		avgWorldPart += f.worldParticles;
		avgOnscreenPart += f.onscreenParticles;
		if (f.drawCalls > maxDraws) maxDraws = f.drawCalls;
		if (f.triangles > maxTris) maxTris = f.triangles;
		if (f.worldParticles > maxWorldPart) maxWorldPart = f.worldParticles;
		if (f.onscreenParticles > maxOnscreenPart) maxOnscreenPart = f.onscreenParticles;
	}
	if (timedFrames > 0)
	{
		const double d = static_cast<double>(timedFrames);
		avgDraws /= d;
		avgTris /= d;
		avgPbinds /= d;
		avgTbinds /= d;
		avgWorldPart /= d;
		avgOnscreenPart /= d;
	}

	const StatsSummary wallStats = computeStats(std::move(wallMsVals));
	const StatsSummary renderCpuStats = computeStats(std::move(renderCpuVals));
	const StatsSummary gpuStats = computeStats(std::move(gpuMsVals));
	const StatsSummary vkBeginStats = computeStats(std::move(vkBeginVals));
	const StatsSummary vkSubmitStats = computeStats(std::move(vkSubmitVals));

	const double measuredWallSec = g_bench.measureStarted
		? std::max(1e-6, elapsedMs(g_bench.measureStartTime, g_bench.measureEndTime) / 1000.0)
		: 0.0;
	const double effectiveRenderSec = (sumWallMs > 0.0) ? (sumWallMs / 1000.0) : measuredWallSec;
	const double avgFps = (wallStats.count > 0 && effectiveRenderSec > 0.0)
		? (static_cast<double>(wallStats.count) / effectiveRenderSec)
		: 0.0;
	const double low1Fps = (wallStats.low1PctMs > 0.0) ? (1000.0 / wallStats.low1PctMs) : 0.0;
	const double low01Fps = (wallStats.low01PctMs > 0.0) ? (1000.0 / wallStats.low01PctMs) : 0.0;
	const double ticksPerSec = (measuredWallSec > 0.0)
		? (static_cast<double>(g_bench.ticks.size()) / measuredWallSec)
		: 0.0;
	const double simSpeedRatio = ticksPerSec / static_cast<double>(LOGICFRAMES_PER_SECOND);

	const char* crcStatus = (g_bench.crcChecks == 0)
		? "unverified"
		: ((g_bench.crcMismatches == 0) ? "matched" : "mismatch");

	const UnsignedInt finalLogicFrame = TheGameLogic ? TheGameLogic->getFrame() : 0u;
	const Bool windowCompleted = (g_bench.endFrame == 0u) ? TRUE : (finalLogicFrame >= g_bench.endFrame);
	const Bool crcValid = (!g_bench.strictCrc) || (g_bench.crcMismatches == 0u);
	const Bool validRun = windowCompleted && crcValid &&
		((g_bench.mode == ZhrBenchmark::MODE_LOGIC) ? (!g_bench.ticks.empty()) : (wallStats.count > 0));

	// 4. Write summary.json
	const std::string summaryPath = g_bench.outDir + "/summary.json";
	if (FILE* fp = std::fopen(summaryPath.c_str(), "wb"))
	{
		const char* modeName = (g_bench.mode == ZhrBenchmark::MODE_LOGIC) ? "logic" : "render";
		const char* camName = (g_bench.camMode == CAM_FIXED) ? "fixed" : ((g_bench.camMode == CAM_ORBIT) ? "orbit" : "replay");

		std::fprintf(fp, "{\n");
		std::fprintf(fp, "  \"label\": \"%s\",\n", jsonEscape(g_bench.runLabel).c_str());
		std::fprintf(fp, "  \"mode\": \"%s\",\n", modeName);
		std::fprintf(fp, "  \"replay\": \"%s\",\n", jsonEscape(g_bench.replayPath).c_str());
		std::fprintf(fp, "  \"valid\": %s,\n", validRun ? "true" : "false");
		std::fprintf(fp, "  \"window_completed\": %s,\n", windowCompleted ? "true" : "false");
		std::fprintf(fp, "  \"reached_eof\": %s,\n", reachedEof ? "true" : "false");
		std::fprintf(fp, "  \"start_frame\": %u,\n", g_bench.startFrame);
		std::fprintf(fp, "  \"end_frame\": %u,\n", g_bench.endFrame);
		std::fprintf(fp, "  \"final_logic_frame\": %u,\n", finalLogicFrame);
		std::fprintf(fp, "  \"warmup_frames\": %u,\n", g_bench.warmupFrames);
		std::fprintf(fp, "  \"lockstep_render\": %s,\n", g_bench.lockstepRender ? "true" : "false");
		std::fprintf(fp, "  \"camera_mode\": \"%s\",\n", camName);
		std::fprintf(fp, "  \"measured_wall_sec\": %.4f,\n", measuredWallSec);
		std::fprintf(fp, "  \"effective_render_sec\": %.4f,\n", effectiveRenderSec);

		std::fprintf(fp, "  \"crc\": {\n");
		std::fprintf(fp, "    \"status\": \"%s\",\n", crcStatus);
		std::fprintf(fp, "    \"strict\": %s,\n", g_bench.strictCrc ? "true" : "false");
		std::fprintf(fp, "    \"checks\": %u,\n", g_bench.crcChecks);
		std::fprintf(fp, "    \"mismatches\": %u,\n", g_bench.crcMismatches);
		std::fprintf(fp, "    \"first_mismatch_frame\": %d\n", g_bench.firstMismatchFrame);
		std::fprintf(fp, "  },\n");

		std::fprintf(fp, "  \"graphics\": {\n");
		std::fprintf(fp, "    \"device_name\": \"%s\",\n", jsonEscape(g_bench.gpuDeviceName).c_str());
		std::fprintf(fp, "    \"width\": %u,\n", g_bench.lastVkStats.width);
		std::fprintf(fp, "    \"height\": %u,\n", g_bench.lastVkStats.height);
		std::fprintf(fp, "    \"graphics_mode\": %u,\n", g_bench.lastVkStats.graphicsMode);
		std::fprintf(fp, "    \"pbr_lighting\": %u,\n", g_bench.lastVkStats.pbrLighting);
		std::fprintf(fp, "    \"post_fx\": %u,\n", g_bench.lastVkStats.postFx);
		std::fprintf(fp, "    \"remaster_textures\": %u,\n", g_bench.lastVkStats.remasterTextures);
		std::fprintf(fp, "    \"mesh_smoothing\": %u,\n", g_bench.lastVkStats.meshSmoothing);
		std::fprintf(fp, "    \"msaa_samples\": %u,\n", g_bench.lastVkStats.msaaSamples);
		std::fprintf(fp, "    \"smaa_enabled\": %u,\n", g_bench.lastVkStats.smaaEnabled);
		std::fprintf(fp, "    \"is_offscreen\": %u,\n", g_bench.lastVkStats.isOffscreen);
		std::fprintf(fp, "    \"vram_used_mb\": %.2f,\n", static_cast<double>(g_bench.lastVkStats.vramUsedBytes) / (1024.0 * 1024.0));
		std::fprintf(fp, "    \"vram_budget_mb\": %.2f\n", static_cast<double>(g_bench.lastVkStats.vramBudgetBytes) / (1024.0 * 1024.0));
		std::fprintf(fp, "  },\n");

		std::fprintf(fp, "  \"simulation\": {\n");
		std::fprintf(fp, "    \"ticks\": %zu,\n", tickStats.count);
		std::fprintf(fp, "    \"ticks_per_sec\": %.2f,\n", ticksPerSec);
		std::fprintf(fp, "    \"sim_speed_ratio\": %.3f,\n", simSpeedRatio);
		std::fprintf(fp, "    \"logic_ms_mean\": %.4f,\n", tickStats.mean);
		std::fprintf(fp, "    \"logic_ms_min\": %.4f,\n", tickStats.minVal);
		std::fprintf(fp, "    \"logic_ms_p50\": %.4f,\n", tickStats.p50);
		std::fprintf(fp, "    \"logic_ms_p95\": %.4f,\n", tickStats.p95);
		std::fprintf(fp, "    \"logic_ms_p99\": %.4f,\n", tickStats.p99);
		std::fprintf(fp, "    \"logic_ms_max\": %.4f,\n", tickStats.maxVal);
		std::fprintf(fp, "    \"avg_active_units\": %.1f,\n", avgActiveUnits);
		std::fprintf(fp, "    \"max_active_units\": %u,\n", maxActiveUnits);
		std::fprintf(fp, "    \"avg_total_objects\": %.1f,\n", avgTotalObjects);
		std::fprintf(fp, "    \"max_total_objects\": %u\n", maxTotalObjects);
		std::fprintf(fp, "  },\n");

		std::fprintf(fp, "  \"render\": {\n");
		std::fprintf(fp, "    \"frames\": %zu,\n", wallStats.count);
		std::fprintf(fp, "    \"avg_fps\": %.2f,\n", avgFps);
		std::fprintf(fp, "    \"low_1pct_fps\": %.2f,\n", low1Fps);
		std::fprintf(fp, "    \"low_0_1pct_fps\": %.2f,\n", low01Fps);
		std::fprintf(fp, "    \"wall_ms_mean\": %.4f,\n", wallStats.mean);
		std::fprintf(fp, "    \"wall_ms_min\": %.4f,\n", wallStats.minVal);
		std::fprintf(fp, "    \"wall_ms_p50\": %.4f,\n", wallStats.p50);
		std::fprintf(fp, "    \"wall_ms_p95\": %.4f,\n", wallStats.p95);
		std::fprintf(fp, "    \"wall_ms_p99\": %.4f,\n", wallStats.p99);
		std::fprintf(fp, "    \"wall_ms_max\": %.4f,\n", wallStats.maxVal);
		std::fprintf(fp, "    \"low_1pct_ms\": %.4f,\n", wallStats.low1PctMs);
		std::fprintf(fp, "    \"low_1pct_samples\": %zu,\n", wallStats.low1PctCount);
		std::fprintf(fp, "    \"low_0_1pct_ms\": %.4f,\n", wallStats.low01PctMs);
		std::fprintf(fp, "    \"low_0_1pct_samples\": %zu,\n", wallStats.low01PctCount);
		std::fprintf(fp, "    \"render_cpu_ms_mean\": %.4f,\n", renderCpuStats.mean);
		std::fprintf(fp, "    \"render_cpu_ms_p95\": %.4f,\n", renderCpuStats.p95);
		std::fprintf(fp, "    \"render_cpu_ms_p99\": %.4f,\n", renderCpuStats.p99);
		std::fprintf(fp, "    \"vk_begin_ms_mean\": %.4f,\n", vkBeginStats.mean);
		std::fprintf(fp, "    \"vk_submit_ms_mean\": %.4f,\n", vkSubmitStats.mean);
		std::fprintf(fp, "    \"gpu_ms_samples\": %zu,\n", gpuStats.count);
		std::fprintf(fp, "    \"gpu_ms_mean\": %.4f,\n", gpuStats.mean);
		std::fprintf(fp, "    \"gpu_ms_p50\": %.4f,\n", gpuStats.p50);
		std::fprintf(fp, "    \"gpu_ms_p95\": %.4f,\n", gpuStats.p95);
		std::fprintf(fp, "    \"gpu_ms_p99\": %.4f,\n", gpuStats.p99);
		std::fprintf(fp, "    \"gpu_ms_max\": %.4f,\n", gpuStats.maxVal);
		std::fprintf(fp, "    \"avg_draw_calls\": %.1f,\n", avgDraws);
		std::fprintf(fp, "    \"max_draw_calls\": %u,\n", maxDraws);
		std::fprintf(fp, "    \"avg_triangles\": %.1f,\n", avgTris);
		std::fprintf(fp, "    \"max_triangles\": %u,\n", maxTris);
		std::fprintf(fp, "    \"avg_pipeline_binds\": %.1f,\n", avgPbinds);
		std::fprintf(fp, "    \"avg_texture_binds\": %.1f,\n", avgTbinds);
		std::fprintf(fp, "    \"avg_world_particles\": %.1f,\n", avgWorldPart);
		std::fprintf(fp, "    \"max_world_particles\": %u,\n", maxWorldPart);
		std::fprintf(fp, "    \"avg_onscreen_particles\": %.1f,\n", avgOnscreenPart);
		std::fprintf(fp, "    \"max_onscreen_particles\": %u\n", maxOnscreenPart);
		std::fprintf(fp, "  }\n");
		std::fprintf(fp, "}\n");
		std::fclose(fp);
	}

	if (g_bench.mode == ZhrBenchmark::MODE_LOGIC)
	{
		std::printf("[ZHR-BENCH] LOGIC [%s]: %zu ticks in %.2fs -> %.1f ticks/s (%.2fx RT) | logic_ms mean=%.2f p95=%.2f p99=%.2f | units=%.0f (max %u) | crc=%s (%u/%u)\n",
			g_bench.runLabel.c_str(), tickStats.count, measuredWallSec, ticksPerSec, simSpeedRatio,
			tickStats.mean, tickStats.p95, tickStats.p99, avgActiveUnits, maxActiveUnits,
			crcStatus, g_bench.crcChecks - g_bench.crcMismatches, g_bench.crcChecks);
	}
	else
	{
		std::printf("[ZHR-BENCH] RENDER [%s]: %.1f FPS (1%%=%.1f, 0.1%%=%.1f) | wall=%.2fms cpu_draw=%.2fms gpu=%.2fms logic=%.2fms | draws=%.0f tris=%.0f particles=%.0f | sim=%.2fx | crc=%s\n",
			g_bench.runLabel.c_str(), avgFps, low1Fps, low01Fps,
			wallStats.mean, renderCpuStats.mean, gpuStats.mean, tickStats.mean,
			avgDraws, avgTris, avgOnscreenPart, simSpeedRatio, crcStatus);
	}
	std::fflush(stdout);
	std::_Exit(validRun ? 0 : 2);
}

void launchGiantBattleRecordSkirmish()
{
	if (g_bench.recordLaunched || !TheMapCache || !TheGameLogic || TheGameLogic->isInGame())
		return;
	g_bench.recordLaunched = TRUE;

	AsciiString needle(g_bench.recordMap.c_str());
	needle.toLower();
	AsciiString matchedMap;
	const MapMetaData* matchedMeta = nullptr;
	for (MapCache::const_iterator it = TheMapCache->begin(); it != TheMapCache->end(); ++it)
	{
		if (std::strstr(it->first.str(), needle.str()) != nullptr && it->second.m_isMultiplayer)
		{
			matchedMap = it->first;
			matchedMeta = &it->second;
			break;
		}
	}
	if (matchedMap.isEmpty() || !matchedMeta)
	{
		std::printf("[ZHR-BENCH] ERROR: could not find multiplayer map matching '%s'\n", g_bench.recordMap.c_str());
		std::fflush(stdout);
		std::_Exit(3);
	}

	if (!TheSkirmishGameInfo)
		TheSkirmishGameInfo = NEW SkirmishGameInfo;
	TheSkirmishGameInfo->init();
	TheSkirmishGameInfo->clearSlotList();
	TheSkirmishGameInfo->reset();
	TheSkirmishGameInfo->enterGame();
	TheSkirmishGameInfo->setMap(matchedMap);
	TheSkirmishGameInfo->setMapCRC(matchedMeta->m_CRC);
	TheSkirmishGameInfo->setMapSize(matchedMeta->m_filesize);
	TheSkirmishGameInfo->setSeed(static_cast<Int>(g_bench.recordSeed));

	Money cash;
	cash.deposit(g_bench.recordCash, FALSE);
	TheSkirmishGameInfo->setStartingCash(cash);
	TheSkirmishGameInfo->setSuperweaponRestriction(0);

	// Slot 0: pure observer so 7 Brutal AI Generals wage uninterrupted all-out war
	if (GameSlot* s0 = TheSkirmishGameInfo->getSlot(0))
	{
		s0->setState(SLOT_PLAYER, UnicodeString(L"BenchmarkObserver"));
		s0->setIP(1);
		s0->setPlayerTemplate(PLAYERTEMPLATE_OBSERVER);
		s0->setColor(-1);
		s0->setStartPos(-1);
		s0->setTeamNumber(-1);
	}
	TheSkirmishGameInfo->setLocalIP(1);

	// 7 diverse Zero Hour Brutal AI Generals (3 vs 4) covering superweapons, air, tanks, lasers, nukes, toxins, demo
	struct AiSlotDef
	{
		const char* faction;
		Int team;
		Int color;
		Int startPos;
	};
	const AiSlotDef aiDefs[7] = {
		{ "FactionAmericaSuperWeaponGeneral", 0, 0, 0 },
		{ "FactionChinaNukeGeneral",          0, 1, 1 },
		{ "FactionGLAToxinGeneral",           0, 2, 2 },
		{ "FactionAmericaAirForceGeneral",    1, 3, 3 },
		{ "FactionChinaTankGeneral",          1, 4, 4 },
		{ "FactionGLADemolitionGeneral",      1, 5, 5 },
		{ "FactionAmericaLaserGeneral",       1, 6, 6 },
	};

	const Int maxSlots = std::min<Int>(7, std::max<Int>(1, matchedMeta->m_numPlayers - 1));
	for (Int i = 0; i < maxSlots; ++i)
	{
		GameSlot* s = TheSkirmishGameInfo->getSlot(i + 1);
		if (!s) continue;
		Int tmpl = ThePlayerTemplateStore ? ThePlayerTemplateStore->getTemplateNumByName(aiDefs[i].faction) : -1;
		if (tmpl < 0 && ThePlayerTemplateStore) tmpl = ThePlayerTemplateStore->getTemplateNumByName("FactionAmerica");
		if (tmpl < 0) tmpl = 0;

		s->setState(SLOT_BRUTAL_AI);
		s->setPlayerTemplate(tmpl);
		s->setColor(aiDefs[i].color);
		s->setStartPos(aiDefs[i].startPos);
		s->setTeamNumber(aiDefs[i].team);
	}

	TheWritableGlobalData->m_mapName = matchedMap;
	TheSkirmishGameInfo->startGame(0);
	InitRandom(TheSkirmishGameInfo->getSeed());

	GameMessage* msg = TheMessageStream->appendMessage(GameMessage::MSG_NEW_GAME);
	msg->appendIntegerArgument(GAME_SKIRMISH);
	msg->appendIntegerArgument(DIFFICULTY_HARD);
	msg->appendIntegerArgument(0);
	msg->appendIntegerArgument(30);

	std::printf("[ZHR-BENCH] Recording %d-AI Brutal giant battle on '%s' (cash=%u, seed=%u, target_frames=%u)\n",
		maxSlots, matchedMap.str(), g_bench.recordCash, g_bench.recordSeed, g_bench.endFrame);
	std::fflush(stdout);
}

} // namespace

void ZhrBenchmark::initFromEnv()
{
	if (g_bench.initialized)
		return;
	g_bench.initialized = TRUE;

	const char* modeEnv = envStr("ZHR_BENCH_MODE");
	if (!modeEnv)
	{
		g_bench.mode = MODE_NONE;
		return;
	}

	if (std::strcmp(modeEnv, "logic") == 0)
		g_bench.mode = MODE_LOGIC;
	else if (std::strcmp(modeEnv, "render") == 0)
		g_bench.mode = MODE_RENDER;
	else if (std::strcmp(modeEnv, "discover") == 0)
		g_bench.mode = MODE_DISCOVER;
	else if (std::strcmp(modeEnv, "record") == 0)
		g_bench.mode = MODE_RECORD;
	else
	{
		g_bench.mode = MODE_NONE;
		return;
	}

	if (const char* dir = envStr("ZHR_BENCH_OUT_DIR"))
		g_bench.outDir = dir;
	else
		g_bench.outDir = ".";

	if (const char* lbl = envStr("ZHR_BENCH_LABEL"))
		g_bench.runLabel = lbl;
	else
		g_bench.runLabel = modeEnv;

	g_bench.startFrame = envUint("ZHR_BENCH_START_FRAME", 0u);
	g_bench.endFrame = envUint("ZHR_BENCH_END_FRAME", (g_bench.mode == MODE_RECORD) ? 18000u : 0u);
	g_bench.warmupFrames = envUint("ZHR_BENCH_WARMUP_FRAMES", 60u);
	g_bench.lockstepRender = envBool("ZHR_BENCH_LOCKSTEP_RENDER", FALSE);
	g_bench.hideHud = envBool("ZHR_BENCH_HIDE_HUD", TRUE);
	g_bench.fixedShaderTime = envBool("ZHR_BENCH_FIXED_TIME", TRUE);
	g_bench.strictCrc = envBool("ZHR_BENCH_STRICT_CRC", FALSE);
	g_bench.captureShots = envBool("ZHR_BENCH_CAPTURE_SHOTS", TRUE);
	g_bench.discoverWindowFrames = envUint("ZHR_BENCH_WINDOW_FRAMES", 450u);

	if (const char* cam = envStr("ZHR_BENCH_CAMERA"))
		parseCameraSpec(cam);

	if (const char* rm = envStr("ZHR_BENCH_RECORD_MAP"))
		g_bench.recordMap = rm;
	if (const char* ro = envStr("ZHR_BENCH_RECORD_OUT"))
		g_bench.recordOutPath = ro;
	g_bench.recordCash = envUint("ZHR_BENCH_RECORD_CASH", 50000u);
	g_bench.recordSeed = envUint("ZHR_BENCH_RECORD_SEED", 133742u);

	if (g_bench.mode == MODE_RECORD)
	{
		g_bench.inFastForward = TRUE;
	}
	else if (g_bench.mode == MODE_RENDER)
	{
		const UnsignedInt warmupStart = (g_bench.startFrame > g_bench.warmupFrames)
			? (g_bench.startFrame - g_bench.warmupFrames)
			: 0u;
		g_bench.inFastForward = (warmupStart > 0u) ? TRUE : FALSE;
		g_bench.ticks.reserve(2048);
		g_bench.frames.reserve(16384);
	}
	else if (g_bench.mode == MODE_LOGIC)
	{
		g_bench.ticks.reserve(32768);
	}
}

Bool ZhrBenchmark::isActive()
{
	initFromEnv();
	return g_bench.mode != MODE_NONE;
}

ZhrBenchmark::Mode ZhrBenchmark::getMode()
{
	initFromEnv();
	return g_bench.mode;
}

Bool ZhrBenchmark::isFastForwarding()
{
	initFromEnv();
	return g_bench.inFastForward;
}

Bool ZhrBenchmark::shouldSuppressDraw()
{
	initFromEnv();
	if (g_bench.mode == MODE_RECORD)
		return TRUE;
	if (g_bench.mode == MODE_RENDER && g_bench.inFastForward)
		return TRUE;
	return FALSE;
}

Bool ZhrBenchmark::isLockstepRender()
{
	initFromEnv();
	return (g_bench.mode == MODE_RENDER && g_bench.lockstepRender) ? TRUE : FALSE;
}

Bool ZhrBenchmark::isNonBlockingCrcCheck()
{
	initFromEnv();
	return (g_bench.mode != MODE_NONE) ? TRUE : FALSE;
}

void ZhrBenchmark::setReplayPath(const char* path)
{
	initFromEnv();
	if (path)
		g_bench.replayPath = path;
}

void ZhrBenchmark::onEnginePreUpdate(Real& logicTimeAccumulator)
{
	initFromEnv();
	if (g_bench.mode == MODE_NONE)
		return;

	if (g_bench.mode == MODE_RECORD)
	{
		launchGiantBattleRecordSkirmish();
		if (TheFramePacer)
			TheFramePacer->enableFramesPerSecondLimit(FALSE);
		if (TheWritableGlobalData)
		{
			TheWritableGlobalData->m_useFpsLimit = FALSE;
			TheWritableGlobalData->m_TiVOFastMode = FALSE;
		}
		return;
	}

	if (g_bench.mode != MODE_RENDER)
		return;

	if (!TheGameLogic || !TheGameLogic->isInGame())
		return;

	const UnsignedInt frame = TheGameLogic->getFrame();
	const UnsignedInt warmupStart = (g_bench.startFrame > g_bench.warmupFrames)
		? (g_bench.startFrame - g_bench.warmupFrames)
		: 0u;

	if (g_bench.inFastForward && frame >= warmupStart)
	{
		g_bench.inFastForward = FALSE;
		g_bench.warmupEntered = TRUE;
		logicTimeAccumulator = 0.0f;
		if (TheFramePacer)
		{
			TheFramePacer->enableFramesPerSecondLimit(FALSE);
			TheFramePacer->enableLogicTimeScale(TRUE);
			TheFramePacer->setLogicTimeScaleFps(LOGICFRAMES_PER_SECOND);
			TheFramePacer->reset();
		}
		if (TheWritableGlobalData)
		{
			TheWritableGlobalData->m_useFpsLimit = FALSE;
			TheWritableGlobalData->m_TiVOFastMode = FALSE;
		}
		std::printf("[ZHR-BENCH] Fast-forward complete at frame %u -> warming up until frame %u\n", frame, g_bench.startFrame);
		std::fflush(stdout);
	}

	if (!g_bench.inFastForward)
	{
		if (TheWritableGlobalData)
		{
			TheWritableGlobalData->m_useFpsLimit = FALSE;
			TheWritableGlobalData->m_TiVOFastMode = FALSE;
		}
		if (TheFramePacer)
		{
			TheFramePacer->enableFramesPerSecondLimit(FALSE);
			TheFramePacer->enableLogicTimeScale(TRUE);
			TheFramePacer->setLogicTimeScaleFps(LOGICFRAMES_PER_SECOND);
		}
	}

	if (!g_bench.measureStarted && frame >= g_bench.startFrame)
	{
		g_bench.measureStarted = TRUE;
		g_bench.measureStartTime = SteadyClock::now();
		g_bench.hasLastRenderTime = FALSE;
		g_bench.accumLogicMsSinceLastRender = 0.0;
		if (TheDisplay && g_bench.gpuDeviceName.empty())
		{
			char devBuf[256] = {};
			TheDisplay->getVulkanDeviceName(devBuf, sizeof(devBuf));
			g_bench.gpuDeviceName = devBuf;
		}
		std::printf("[ZHR-BENCH] Measurement started at frame %u -> target end_frame %u\n", frame, g_bench.endFrame);
		std::fflush(stdout);
	}

	if (g_bench.endFrame > 0u && frame >= g_bench.endFrame)
	{
		writeReportsAndExit(FALSE);
	}
}

void ZhrBenchmark::onPreDisplayDraw()
{
	if (g_bench.mode != MODE_RENDER || g_bench.inFastForward)
		return;
	if (!TheGameLogic || !TheGameLogic->isInGame())
		return;

	const UnsignedInt frame = TheGameLogic->getFrame();
	if (g_bench.hideHud && !g_bench.hudHiddenApplied && frame >= 5u)
	{
		g_bench.hudHiddenApplied = TRUE;
		HideControlBar(TRUE);
	}
	applyBenchmarkCamera(frame);

	if (g_bench.fixedShaderTime && TheDisplay)
	{
		TheDisplay->setVulkanShaderTimeOverride(static_cast<Real>(frame) / static_cast<Real>(LOGICFRAMES_PER_SECOND));
	}

	if (g_bench.measureStarted)
	{
		g_bench.preDrawTime = SteadyClock::now();
	}
}

void ZhrBenchmark::onPostDisplayDraw()
{
	if (g_bench.mode != MODE_RENDER || g_bench.inFastForward || !g_bench.measureStarted)
		return;
	if (!TheGameLogic || !TheGameLogic->isInGame())
		return;

	const SteadyClock::time_point now = SteadyClock::now();
	const double renderCpuMs = elapsedMs(g_bench.preDrawTime, now);
	const double wallMs = g_bench.hasLastRenderTime ? elapsedMs(g_bench.lastRenderTime, now) : 0.0;
	g_bench.lastRenderTime = now;
	g_bench.hasLastRenderTime = TRUE;

	const UnsignedInt frame = TheGameLogic->getFrame();

	Display::VulkanFrameBenchmarkStats vk{};
	if (TheDisplay && TheDisplay->getVulkanLastFrameStats(vk))
	{
		g_bench.lastVkStats = vk;
		g_bench.hasVkStats = TRUE;
	}

	FrameSample sample{};
	sample.renderIdx = g_bench.renderCounter++;
	sample.logicFrame = frame;
	sample.wallMs = wallMs;
	sample.renderCpuMs = renderCpuMs;
	sample.logicCpuMs = g_bench.accumLogicMsSinceLastRender;
	g_bench.accumLogicMsSinceLastRender = 0.0;

	if (g_bench.hasVkStats)
	{
		sample.vkBeginMs = vk.cpuBeginMs;
		sample.vkSubmitMs = vk.cpuSubmitMs;
		sample.vkPresentMs = vk.cpuPresentMs;
		sample.gpuFrameMs = vk.gpuFrameMs;
		sample.drawCalls = vk.drawCalls;
		sample.triangles = vk.triangles;
		sample.pipelineBinds = vk.pipelineBinds;
		sample.textureBinds = vk.textureBinds;
		sample.liveTextures = vk.liveTextures;
		sample.remasteredTextures = vk.remasteredTextures;
	}

	if (TheParticleSystemManager)
	{
		sample.worldParticles = TheParticleSystemManager->getParticleCount();
		sample.onscreenParticles = static_cast<UnsignedInt>(std::max<Int>(0, TheParticleSystemManager->getOnScreenParticleCount()));
	}
	sample.activeUnits = g_bench.lastActiveUnitCount;

	if (TheTacticalView)
	{
		const Coord3D pos = TheTacticalView->get3DCameraPosition();
		sample.camX = pos.x;
		sample.camY = pos.y;
		sample.camZ = pos.z;
	}
	sample.isCaptureFrame = FALSE;
	g_bench.frames.push_back(sample);

	// Optional untimed verification screenshot at the midpoint of the measured window.
	if (g_bench.captureShots && TheDisplay && g_bench.endFrame > g_bench.startFrame)
	{
		const UnsignedInt midFrame = g_bench.startFrame + (g_bench.endFrame - g_bench.startFrame) / 2u;
		if (!g_bench.shotMidDone && frame >= midFrame)
		{
			g_bench.shotMidDone = TRUE;
			std::error_code ec;
			std::filesystem::create_directories(g_bench.outDir, ec);
			const std::string pngPath = g_bench.outDir + "/battle_mid.png";
			const std::string statsPath = g_bench.outDir + "/battle_mid.stats.txt";
			TheDisplay->requestVulkanCapture(pngPath.c_str(), statsPath.c_str());
			TheDisplay->DRAW();
			// Reset wall-interval anchor so screenshot readback never leaks into next frame's wall_ms
			g_bench.lastRenderTime = SteadyClock::now();
			if (TheFramePacer)
				TheFramePacer->reset();
		}
	}
}

void ZhrBenchmark::onPreLogicTick()
{
	if (g_bench.mode == MODE_NONE)
		return;
	g_bench.preLogicTime = SteadyClock::now();
}

void ZhrBenchmark::onPostLogicTick()
{
	if (g_bench.mode == MODE_NONE || !TheGameLogic || !TheGameLogic->isInGame())
		return;

	const double logicMs = elapsedMs(g_bench.preLogicTime, SteadyClock::now());
	const UnsignedInt frame = TheGameLogic->getFrame();

	if (frame == g_bench.lastRecordedLogicFrame)
		return;
	g_bench.lastRecordedLogicFrame = frame;

	if (g_bench.mode == MODE_RECORD)
	{
		if (frame % 900u == 0u && frame > 0u)
		{
			UnsignedInt cu = 0, tot = 0;
			countLiveObjects(cu, tot);
			g_bench.lastActiveUnitCount = cu;
			g_bench.lastTotalObjectCount = tot;
			std::printf("[ZHR-BENCH] Record progress: frame %u/%u (%.1f min) | objects=%u combat_units=%u\n",
				frame, g_bench.endFrame, static_cast<double>(frame) / 1800.0, tot, cu);
			std::fflush(stdout);
		}
		if (g_bench.endFrame > 0u && frame >= g_bench.endFrame)
		{
			countLiveObjects(g_bench.lastActiveUnitCount, g_bench.lastTotalObjectCount);
			writeReportsAndExit(FALSE);
		}
		return;
	}

	if (g_bench.mode == MODE_DISCOVER)
	{
		if (frame % 30u == 0u)
		{
			sampleDiscoverFrame(frame);
		}
		if (frame % 3000u == 0u && frame > 0u)
		{
			const DiscoverPoint& last = g_bench.discoverPoints.back();
			std::printf("[ZHR-BENCH] Discover scan: frame %u | units=%u firing=%u damaged=%u hot_score=%.1f\n",
				frame, last.combatUnits, last.firingUnits, last.damagedUnits, last.hotScore);
			std::fflush(stdout);
		}
		if (g_bench.endFrame > 0u && frame >= g_bench.endFrame)
		{
			writeReportsAndExit(FALSE);
		}
		return;
	}

	if (g_bench.mode == MODE_LOGIC)
	{
		if (!g_bench.measureStarted && frame >= g_bench.startFrame)
		{
			g_bench.measureStarted = TRUE;
			g_bench.measureStartTime = SteadyClock::now();
		}
		if (g_bench.measureStarted)
		{
			if (frame % 5u == 0u || g_bench.ticks.empty())
				countLiveObjects(g_bench.lastActiveUnitCount, g_bench.lastTotalObjectCount);

			TickSample ts{};
			ts.frame = frame;
			ts.logicMs = logicMs;
			ts.activeUnits = g_bench.lastActiveUnitCount;
			ts.totalObjects = g_bench.lastTotalObjectCount;
			ts.worldParticles = TheParticleSystemManager ? TheParticleSystemManager->getParticleCount() : 0u;
			g_bench.ticks.push_back(ts);

			if (g_bench.endFrame > 0u && frame >= g_bench.endFrame)
			{
				writeReportsAndExit(FALSE);
			}
		}
		return;
	}

	if (g_bench.mode == MODE_RENDER)
	{
		if (g_bench.inFastForward && frame % 1500u == 0u && frame > 0u)
		{
			std::printf("[ZHR-BENCH] Fast-forward: frame %u / %u\n", frame, g_bench.startFrame);
			std::fflush(stdout);
		}
		if (g_bench.measureStarted)
		{
			g_bench.accumLogicMsSinceLastRender += logicMs;
			if (frame % 5u == 0u || g_bench.ticks.empty())
				countLiveObjects(g_bench.lastActiveUnitCount, g_bench.lastTotalObjectCount);

			TickSample ts{};
			ts.frame = frame;
			ts.logicMs = logicMs;
			ts.activeUnits = g_bench.lastActiveUnitCount;
			ts.totalObjects = g_bench.lastTotalObjectCount;
			ts.worldParticles = TheParticleSystemManager ? TheParticleSystemManager->getParticleCount() : 0u;
			g_bench.ticks.push_back(ts);
		}
	}
}

void ZhrBenchmark::onCrcComparison(UnsignedInt frame, UnsignedInt actualCrc, UnsignedInt expectedCrc)
{
	if (g_bench.mode == MODE_NONE)
		return;

	++g_bench.crcChecks;
	const Bool matched = (actualCrc == expectedCrc) ? TRUE : FALSE;
	if (!matched)
	{
		++g_bench.crcMismatches;
		if (g_bench.firstMismatchFrame < 0)
			g_bench.firstMismatchFrame = static_cast<Int>(frame);
	}
	g_bench.crcs.push_back(CrcRecord{ frame, actualCrc, expectedCrc, matched });
}

void ZhrBenchmark::onReplayFinished(Bool reachedEof)
{
	if (g_bench.mode == MODE_NONE)
		return;
	writeReportsAndExit(reachedEof);
}
