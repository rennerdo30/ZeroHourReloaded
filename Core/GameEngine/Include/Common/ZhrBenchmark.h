/*
**	ZeroHourReloaded — Deterministic Giant Battle Replay Benchmark Controller
**
**	Activated solely via ZHR_BENCH_* environment variables; zero overhead when inactive.
**	Supports four modes:
**	  - logic    : Pure headless simulation throughput (-headless -replay <file>)
**	  - render   : Fast-forward prefix + warm-up + uncapped Vulkan 1.3 benchmark (-headlessRender -replay <file>)
**	  - discover : Untimed replay hotspot scan identifying peak battle frame window & world coordinates
**	  - record   : Automated 8-player (1 Observer + 7 Brutal AI) giant battle skirmish replay generator
*/

#pragma once

#include "Lib/BaseType.h"

class ZhrBenchmark
{
public:
	enum Mode
	{
		MODE_NONE = 0,
		MODE_LOGIC,
		MODE_RENDER,
		MODE_DISCOVER,
		MODE_RECORD,
	};

	/// Initializes configuration from ZHR_BENCH_* environment variables once.
	static void initFromEnv();

	static Bool isActive();
	static Mode getMode();

	/// True when the engine should advance one logic tick per turn without frame-pacer sleep
	/// and suppress TheDisplay->DRAW() (fast-forward prefix in render mode, or full record mode).
	static Bool isFastForwarding();

	/// True when TheDisplay->DRAW() should be skipped for the current engine turn.
	static Bool shouldSuppressDraw();

	/// True when render mode is running in 1:1 lockstep (1 render frame per logic tick).
	static Bool isLockstepRender();

	/// True when CRC mismatches should be recorded without pausing the game UI.
	static Bool isNonBlockingCrcCheck();

	/// Called from GameEngine::update() before subsystems update.
	/// Handles record-mode skirmish launch, fast-forward -> warmup transitions, and pacing enforcement.
	static void onEnginePreUpdate(Real& logicTimeAccumulator);

	/// Called right before TheDisplay->DRAW() in GameClient::update().
	/// Applies pinned camera pose, HUD hide policy, deterministic shader clock, and starts draw timer.
	static void onPreDisplayDraw();

	/// Called right after TheDisplay->DRAW() in GameClient::update().
	/// Records Vulkan frame telemetry, wall/CPU/GPU times, and optional untimed verification shots.
	static void onPostDisplayDraw();

	/// Called around TheGameLogic->UPDATE() in both GameEngine::update() and ReplaySimulation.
	static void onPreLogicTick();
	static void onPostLogicTick();

	/// Called from RecorderClass::handleCRCMessage() for every local-player CRC comparison.
	static void onCrcComparison(UnsignedInt frame, UnsignedInt actualCrc, UnsignedInt expectedCrc);

	/// Called when replay playback ends (normal EOF or early termination) to flush reports and exit.
	static void onReplayFinished(Bool reachedEof);

	/// Sets the replay filename for summary metadata.
	static void setReplayPath(const char* path);
};
