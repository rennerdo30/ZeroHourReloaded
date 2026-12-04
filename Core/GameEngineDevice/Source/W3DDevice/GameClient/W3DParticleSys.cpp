/*
**	Command & Conquer Generals Zero Hour(tm)
**	Copyright 2025 Electronic Arts Inc.
**
**	This program is free software: you can redistribute it and/or modify
**	it under the terms of the GNU General Public License as published by
**	the Free Software Foundation, either version 3 of the License, or
**	(at your option) any later version.
**
**	This program is distributed in the hope that it will be useful,
**	but WITHOUT ANY WARRANTY; without even the implied warranty of
**	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
**	GNU General Public License for more details.
**
**	You should have received a copy of the GNU General Public License
**	along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

////////////////////////////////////////////////////////////////////////////////
//																																						//
//  (c) 2001-2003 Electronic Arts Inc.																				//
//																																						//
////////////////////////////////////////////////////////////////////////////////

// W3DParticleSys.cpp
// W3D Particle System implementation
// Author: Michael S. Booth, November 2001

#include "Common/GlobalData.h"
#include "GameClient/Color.h"
#include "W3DDevice/GameClient/W3DParticleSys.h"
#include "W3DDevice/GameClient/W3DAssetManager.h"
#include "W3DDevice/GameClient/W3DDisplay.h"
#include "W3DDevice/GameClient/HeightMap.h"
#include "W3DDevice/GameClient/W3DSmudge.h"
#include "W3DDevice/GameClient/W3DSnow.h"
#include "W3DDevice/GameClient/W3DTerrainParticles.h"
#include "WW3D2/camera.h"
#include "WW3D2/textureatlas.h"

#ifdef ZHR_USE_VULKAN
#include "zhr_ffi.h"
extern "C" void zhr_bridge_set_material_hint(uint32_t hint);
namespace {
struct ZhrParticleHintGuard
{
	explicit ZhrParticleHintGuard(ParticleSystemInfo::ParticleShaderType shaderType)
	{
		uint32_t hint = 0u;
		if (shaderType == ParticleSystemInfo::ALPHA)
			hint = 5u; // Volumetric depth-softened smoke / dust / clouds
		else if (shaderType == ParticleSystemInfo::ADDITIVE)
			hint = 6u; // Volumetric blackbody fire / explosions / plasma
		zhr_bridge_set_material_hint(hint);
	}
	~ZhrParticleHintGuard()
	{
		zhr_bridge_set_material_hint(0u);
	}
};
}
#endif


//------------------------------------------------------------------------------ Performance Timers
//#include "Common/PerfMetrics.h"
//#include "Common/PerfTimer.h"

//-------------------------------------------------------------------------------------------------

static Bool canUseTextureAtlas(const ParticleSystem& system)
{
	return system.isUsingParticles() && system.getParticleAlignment() != ParticleSystemInfo::PARTICLE_ALIGNMENT_CONFORMING;
}

static Bool usesSharedBlendMode(ParticleSystemInfo::ParticleShaderType shaderType, Bool useTextureAtlas)
{
#ifdef ZHR_USE_VULKAN
	// Keep ALPHA (volumetric smoke hint 5u) and ADDITIVE (volumetric fire hint 6u) in distinct non-premultiplied
	// hardware blend batches while still sharing upstream's texture atlas for cross-texture particle batching.
	(void)shaderType;
	(void)useTextureAtlas;
	return FALSE;
#else
	return useTextureAtlas && (shaderType == ParticleSystemInfo::ALPHA || shaderType == ParticleSystemInfo::ADDITIVE);
#endif
}

static ShaderClass getParticleShader(ParticleSystemInfo::ParticleShaderType shaderType, Bool sharedBlend)
{
	if (sharedBlend)
	{
		ShaderClass shader = ShaderClass::_PresetAlphaSpriteShader;
		shader.Set_Src_Blend_Func(ShaderClass::SRCBLEND_ONE);
		return shader;
	}

	switch (shaderType)
	{
		case ParticleSystemInfo::ADDITIVE:
			return ShaderClass::_PresetAdditiveSpriteShader;
		case ParticleSystemInfo::ALPHA:
			return ShaderClass::_PresetAlphaSpriteShader;
		case ParticleSystemInfo::ALPHA_TEST:
			return ShaderClass::_PresetATestSpriteShader;
		case ParticleSystemInfo::MULTIPLY:
			return ShaderClass::_PresetMultiplicativeSpriteShader;
		default:
			return ShaderClass();
	}
}

static Vector4 getVertexColor(const RGBColor& color, Real alpha, ParticleSystemInfo::ParticleShaderType shaderType, Bool sharedBlendMode)
{
	if (sharedBlendMode)
	{
		if (shaderType == ParticleSystemInfo::ADDITIVE)
		{
			return Vector4(color.red, color.green, color.blue, 0.0f);
		}
		if (shaderType == ParticleSystemInfo::ALPHA)
		{
			alpha = clamp(0.0f, alpha, 1.0f);
			return Vector4(clamp(0.0f, color.red, 1.0f) * alpha, clamp(0.0f, color.green, 1.0f) * alpha, clamp(0.0f, color.blue, 1.0f) * alpha, alpha);
		}
	}

	return Vector4(color.red, color.green, color.blue, alpha);
}

W3DParticleSystemManager::W3DParticleSystemManager()
{
	m_batchParticleAlignment = ParticleSystemInfo::PARTICLE_ALIGNMENT_BILLBOARD;
#ifdef ZHR_USE_VULKAN
	m_batchShaderType = ParticleSystemInfo::INVALID_SHADER;
#endif

	m_pointGroup = nullptr;
	m_streakLine = nullptr;
	m_terrainParticles = nullptr;
	m_posBuffer = nullptr;
	m_RGBABuffer = nullptr;
	m_sizeBuffer = nullptr;
	m_angleBuffer = nullptr;
	m_readyToRender = false;

	m_onScreenParticleCount = 0;

	m_pointGroup = NEW PointGroupClass();
	//m_streakLine = nullptr;
	m_streakLine = NEW StreakLineClass();
	m_terrainParticles = NEW W3DTerrainParticles();
	m_textureAtlas = NEW TextureAtlasClass();

	m_posBuffer = NEW_REF( ShareBufferClass<Vector3>, (MAX_POINTS_PER_GROUP, "W3DParticleSystemManager::m_posBuffer") );
	m_RGBABuffer = NEW_REF( ShareBufferClass<Vector4>, (MAX_POINTS_PER_GROUP, "W3DParticleSystemManager::m_RGBABuffer") );
	m_sizeBuffer = NEW_REF( ShareBufferClass<float>, (MAX_POINTS_PER_GROUP, "W3DParticleSystemManager::m_sizeBuffer") );
	m_angleBuffer = NEW_REF( ShareBufferClass<uint8>, (MAX_POINTS_PER_GROUP, "W3DParticleSystemManager::m_angleBuffer") );
}

#include <unordered_map>

namespace {
struct ZhrParticleTexCacheEntry
{
	RefCountPtr<TextureClass> texture;
	RectClass uvRect{0.0f, 0.0f, 1.0f, 1.0f};
	Bool useTextureAtlas{FALSE};
};
struct ZhrParticleTexCacheKey
{
	const ParticleSystemTemplate* tmpl;
	ParticleSystemInfo::ParticleShaderType shaderType;
	Bool canAtlas;
	bool operator==(const ZhrParticleTexCacheKey& o) const noexcept
	{
		return tmpl == o.tmpl && shaderType == o.shaderType && canAtlas == o.canAtlas;
	}
};
struct ZhrParticleTexCacheKeyHash
{
	size_t operator()(const ZhrParticleTexCacheKey& k) const noexcept
	{
		size_t h = std::hash<const void*>{}(k.tmpl);
		h ^= static_cast<size_t>(k.shaderType) * 0x9E3779B97F4A7C15ULL + (h >> 2);
		h ^= static_cast<size_t>(k.canAtlas ? 1u : 0u) * 0xBF58476D1CE4E5B9ULL;
		return h;
	}
};
static std::unordered_map<ZhrParticleTexCacheKey, ZhrParticleTexCacheEntry, ZhrParticleTexCacheKeyHash> g_zhrParticleTexCache;
} // namespace

W3DParticleSystemManager::~W3DParticleSystemManager()
{
	g_zhrParticleTexCache.clear();
	delete m_pointGroup;

//	W3DDisplay::m_3DScene->Remove_Render_Object( m_streakLine );

	if (m_streakLine)
	{
		REF_PTR_RELEASE(m_streakLine);
	}

	delete m_terrainParticles;
	m_terrainParticles = nullptr;
	delete m_textureAtlas;
	m_textureAtlas = nullptr;

	REF_PTR_RELEASE(m_posBuffer);
	REF_PTR_RELEASE(m_RGBABuffer);
	REF_PTR_RELEASE(m_sizeBuffer);
	REF_PTR_RELEASE(m_angleBuffer);
}

void W3DParticleSystemManager::reset()
{
	g_zhrParticleTexCache.clear();
	ParticleSystemManager::reset();
	m_textureAtlas->Reset();
}

/**
 * Hack because DoParticles is called from Flush(), which is called
 * multiple times per frame.  We only want to render once.
 * @todo Clean up the flag/Flush hack.
 */
void W3DParticleSystemManager::queueParticleRender()
{
	m_readyToRender = true;
}

/**
 * Nasty hack to render particles last. Called directly by WW3D::Flush()
 */
void DoParticles( RenderInfoClass &rinfo )
{
	if (TheParticleSystemManager)
		TheParticleSystemManager->doParticles(rinfo);
}

void W3DParticleSystemManager::doParticles(RenderInfoClass &rinfo)
{

	if (m_readyToRender == false)
		return;

	// external mechanism must tell us when it's OK to render again...
	m_readyToRender = false;

	//reset each frame
	/// @todo lorenzen sez: this should be debug only:
	m_onScreenParticleCount = 0;

 	const FrustumClass & frustum = rinfo.Camera.Get_Frustum();
	AABoxClass bbox;

	//Get a bounding box around our visible universe.  Bounded by terrain and the sky
	//so much tighter fitting volume than what's actually visible.  This will cull
	//particles falling under the ground.

 	TheTerrainRenderObject->getMaximumVisibleBox(frustum, &bbox, TRUE);
	m_currentBoundingBox = bbox;

	//@todo lorenzen sez: put these in registers for sure
	Real bcX = bbox.Center.X;
	Real bcY = bbox.Center.Y;
	Real bcZ = bbox.Center.Z;
	Real beX = bbox.Extent.X;
	Real beY = bbox.Extent.Y;
	Real beZ = bbox.Extent.Z;

	unsigned int personalities[MAX_POINTS_PER_GROUP];


	m_fieldParticleCount = 0;

	const Bool drawSmudge = TheSmudgeManager && TheSmudgeManager->getHardwareSupport() && TheGlobalData->m_useHeatEffects;

	if (drawSmudge)
	{
		TheSmudgeManager->resetDraw();
	}

	// Number of particles/points being rendered.
	UnsignedInt pointCount = 0;

	ParticleSystemManager::ParticleSystemList &particleSysList = TheParticleSystemManager->getAllParticleSystems();
	for( ParticleSystemManager::ParticleSystemListIt it = particleSysList.begin(); it != particleSysList.end(); ++it)
	{
		ParticleSystem *sys = (*it);
		if (!sys) {
			continue;
		}

		// only look at particle/point style systems
		if (sys->isUsingDrawables())
			continue;

		// TheSuperHackers @performance Mauller 16/08/2026 Skip processing particle system if no particles are in view.
		UnsignedInt particleCount = 0;
		for (Particle* vp = sys->getFirstParticle(); vp; vp = vp->m_systemNext)
		{
			const Coord3D* pos = vp->getPosition();
			const Real psize = vp->getSize();

			//Test if particle is at the screen or terrain edges.
			if (WWMath::Fabsf_Legacy(pos->x - bcX) > (beX + psize) ||
				WWMath::Fabsf_Legacy(pos->y - bcY) > (beY + psize) ||
				WWMath::Fabsf_Legacy(pos->z - bcZ) > (beZ + psize))
			{
				vp->setIsCulled(true);
				continue;
			}

			vp->setIsCulled(false);
			particleCount++;
		}

		// Particle system has no particles on screen
		if (particleCount == 0)
			continue;

		// Handle smudge type particles
		if (sys->isUsingSmudge())
		{
			if (!drawSmudge)
				continue;

			for (Particle *p = sys->getFirstParticle(); p; p = p->m_systemNext)
			{
				if (p->isCulled())
					continue;

				if (Smudge *smudge = TheSmudgeManager->findSmudge(p))
				{
					// The particle is in view. Draw the smudge!
					smudge->m_draw = true;
				}
			}
			continue;
		}

		// Cached per-template texture & texture-atlas resolution avoids string-hashed asset lookups
		// and atlas searches for every visible particle system on every high-FPS render frame.
		const ParticleSystemInfo::ParticleShaderType shaderType = sys->getShaderType();
		const Bool canAtlas = canUseTextureAtlas(*sys);
		RefCountPtr<TextureClass> texture;
		RectClass uvRect(0.0f, 0.0f, 1.0f, 1.0f);
		Bool useTextureAtlas = FALSE;
		const ParticleSystemTemplate* sysTmpl = sys->getTemplate();
		const ZhrParticleTexCacheKey cacheKey{ sysTmpl, shaderType, canAtlas };
		auto cacheIt = (sysTmpl != nullptr) ? g_zhrParticleTexCache.find(cacheKey) : g_zhrParticleTexCache.end();
		if (cacheIt != g_zhrParticleTexCache.end())
		{
			texture = cacheIt->second.texture;
			uvRect = cacheIt->second.uvRect;
			useTextureAtlas = cacheIt->second.useTextureAtlas;
		}
		else
		{
			texture.Assign_No_Add_Ref(W3DDisplay::m_assetManager->Get_Texture(sys->getParticleTypeName().str()));
			if (canAtlas && texture.Peek() != nullptr)
			{
#ifdef ZHR_USE_VULKAN
				const bool premultiplyAtlas = false;
#else
				const bool premultiplyAtlas = (shaderType == ParticleSystemInfo::ALPHA);
#endif
				const TextureAtlasClass::TextureLocation location = m_textureAtlas->Find_Or_Insert(*texture.Peek(), premultiplyAtlas);
				if (location.page != nullptr)
				{
					texture = location.page;
					uvRect = location.uvRect;
					useTextureAtlas = TRUE;
				}
			}
			if (sysTmpl != nullptr)
			{
				ZhrParticleTexCacheEntry entry;
				entry.texture = texture;
				entry.uvRect = uvRect;
				entry.useTextureAtlas = useTextureAtlas;
				g_zhrParticleTexCache.emplace(cacheKey, std::move(entry));
			}
		}

		const Bool useSharedBlendMode = usesSharedBlendMode(shaderType, useTextureAtlas);
		const ShaderClass shader = getParticleShader(shaderType, useSharedBlendMode);

		const Bool canBatch = sys->isUsingParticles();
		const Bool batchDone = finishedBatch(*sys, texture, shader);
		if (!canBatch || batchDone)
		{
			flushParticleBatch(rinfo, pointCount);
		}

		// setup a new particle batch texture if prior batch was flushed.
		if (canBatch && m_batchTexture == nullptr)
		{
			initializeBatch(*sys, texture, shader);
		}

		UnsignedInt startCount = pointCount;

		// build W3D particle buffer
		Vector3 *posArray = m_posBuffer->Get_Array();
		Real *sizeArray = m_sizeBuffer->Get_Array();
		Vector4 *RGBAArray = m_RGBABuffer->Get_Array();
		uint8 *angleArray = m_angleBuffer->Get_Array();
		const Coord3D *pos;
		Real psize;



		//set-up all the per-particle
		for (Particle *p = sys->getFirstParticle(); p; p = p->m_systemNext)
		{
			if (p->isCulled())
				continue;

			pos = p->getPosition();
			psize = p->getSize();

			m_fieldParticleCount += ( sys->getPriority() == AREA_EFFECT && sys->isFieldParticle() );

			//@todo lorenzen sez: use pointer arithmetic for these arrays
			personalities[pointCount] = p->getPersonality();

			posArray[pointCount].X = pos->x;
			posArray[pointCount].Y = pos->y;
			posArray[pointCount].Z = pos->z;

			sizeArray[pointCount] = psize;

			RGBAArray[pointCount] = getVertexColor(*p->getColor(), p->getAlpha(), shaderType, useSharedBlendMode);

			m_uvRects[pointCount] = uvRect;
			angleArray[pointCount] = (uint8)(p->getAngle() * 255.0f / (2.0f * PI));

			if (++pointCount == MAX_POINTS_PER_GROUP)
			{
				if (!canBatch)
				{
					break;
				}

				// TheSuperHackers @info The Buffer is full mid-system so draw what we have and carry on with the SAME system.
				// This prevents particles being dropped. Bank the stats first as the flush resets count to 0.
				m_onScreenParticleCount += (pointCount - startCount);
				flushParticleBatch(rinfo, pointCount);
				initializeBatch(*sys, texture, shader);
				startCount = 0;
			}
		}

		if (pointCount == startCount)
		{
			continue;	//this system has no particles to render
		}

		const UnsignedInt volumeParticleDepth = sys->getVolumeParticleDepth();

		// Handle drawing streak type particles.
		if ( sys->isUsingStreak() && (pointCount >= 2) )
		{
			m_streakLine->Reset_Line();

			m_streakLine->Set_Texture( texture.Peek() );
			m_streakLine->Set_Shader(shader);

			//UPDATE THE STREAK'S ARRAYS
			m_streakLine->Set_LocsWidthsColors(
				pointCount,
				m_posBuffer->Get_Array(),
				m_sizeBuffer->Get_Array(),
				m_RGBABuffer->Get_Array(),
				&personalities[0]
				);

			//WWASSERT( m_streakLine->Get_Num_Points() == pointCount );

			// This is the happy place for this!
			RGBAArray[0].X = 0;//eliminates the scissor edge on the trailing edge of the streak
			RGBAArray[0].Y = 0;
			RGBAArray[0].Z = 0;
			RGBAArray[0].W = 0;


			//RENDER STREAK!
#ifdef ZHR_USE_VULKAN
			{
				ZhrParticleHintGuard particleGuard(sys->getShaderType());
				m_streakLine->Render( rinfo );
			}
#else
			m_streakLine->Render( rinfo );
#endif
			m_onScreenParticleCount += (pointCount - startCount);
			pointCount = startCount;
		}
		// Handle lone streak type particles by drawing them as regular particles.
		else if (sys->isUsingStreak() && (pointCount == 1))
		{
			m_onScreenParticleCount += (pointCount - startCount);
			initializeBatch(*sys, texture, shader);
			flushParticleBatch(rinfo, pointCount);
			startCount = 0;
		}
		// Handle volumetric type particle systems.
		else if( sys->isUsingVolumeParticles() && volumeParticleDepth > DEFAULT_VOLUME_PARTICLE_DEPTH )
		{
			m_pointGroup->Set_Texture( texture.Peek() );
			m_pointGroup->Set_Flag( PointGroupClass::TRANSFORM, true );	// transform to screen space
			m_pointGroup->Set_Shader(shader);

			/// @todo Use both QUADS and TRIS for particles
			m_pointGroup->Set_Point_Mode( PointGroupClass::QUADS );
			m_pointGroup->Set_Arrays( m_posBuffer, m_RGBABuffer, nullptr, m_sizeBuffer, m_angleBuffer, nullptr, pointCount );
			m_pointGroup->Set_Billboard(sys->getParticleAlignment() == ParticleSystemInfo::PARTICLE_ALIGNMENT_BILLBOARD);

			/// @todo Support animated texture particles
			/// @todo lorenzen sez: unimplemented code wastes cpu cycles
			m_pointGroup->Set_Point_Frame( 0 );

#ifdef ZHR_USE_VULKAN
			{
				ZhrParticleHintGuard particleGuard(sys->getShaderType());
				m_pointGroup->RenderVolumeParticle( rinfo, volumeParticleDepth);
			}
#else
			m_pointGroup->RenderVolumeParticle( rinfo, volumeParticleDepth);
#endif
			m_onScreenParticleCount += (pointCount - startCount);
			pointCount = startCount;
		}


		/// @todo lorenzen sez: this should be debug only:
		//add particle count to total
		m_onScreenParticleCount += (pointCount - startCount);

	/*
		// draw the wind vector for this particle system on the screen
		UnsignedInt width = TheDisplay->getWidth();
		UnsignedInt height = TheDisplay->getHeight();
		Coord3D worldStart, worldEnd;
		ICoord2D pixelStart, pixelEnd;
		sys->getPosition( &worldStart );
		worldEnd.x = Cos( sys->getWindAngle() ) * 50.0f + worldStart.x;
		worldEnd.y = Sin( sys->getWindAngle() ) * 50.0f + worldStart.y;
		worldEnd.z = worldStart.z;
		TheTacticalView->worldToScreen( &worldStart, &pixelStart );
		TheTacticalView->worldToScreen( &worldEnd, &pixelEnd );
		Color colorStart = GameMakeColor( 255, 255, 255, 255 );
		Color colorEnd = GameMakeColor( 255, 128, 128, 255 );
		TheDisplay->drawLine( pixelStart.x, pixelStart.y, pixelEnd.x, pixelEnd.y, 1.0f, colorStart, colorEnd );
	*/


	}

	// TheSuperHackers @info Flush the last batch if one is pending.
	flushParticleBatch(rinfo, pointCount);

		/// @todo lorenzen sez: this should be debug only:
	TheParticleSystemManager->setOnScreenParticleCount(m_onScreenParticleCount);

	//Draw any particles belonging to weather effects
	if (TheSnowManager)
		((W3DSnowManager *)TheSnowManager)->render(rinfo);

	//Now process screen smudges which are particles that distort the background behind them.
	if(TheSmudgeManager)
	{
		((W3DSmudgeManager *)TheSmudgeManager)->render(rinfo);
	}
}

Bool W3DParticleSystemManager::finishedBatch(const ParticleSystem& system, const RefCountPtr<TextureClass>& texture, const ShaderClass& shader)
{
	return texture.Peek() != m_batchTexture.Peek() ||
		shader.Get_Bits() != m_batchShader.Get_Bits() ||
#ifdef ZHR_USE_VULKAN
		system.getShaderType() != m_batchShaderType ||
#endif
		system.getParticleAlignment() != m_batchParticleAlignment;
}

void W3DParticleSystemManager::initializeBatch(const ParticleSystem& system, const RefCountPtr<TextureClass>& texture, const ShaderClass& shader)
{
	m_batchTexture = texture;
	m_batchShader = shader;
#ifdef ZHR_USE_VULKAN
	m_batchShaderType = system.getShaderType();
#endif
	m_batchParticleAlignment = system.getParticleAlignment();
}

void W3DParticleSystemManager::flushParticleBatch(RenderInfoClass& rinfo, UnsignedInt& pointCount)
{
	if (pointCount > 0)
	{
		if (m_batchParticleAlignment == ParticleSystemInfo::PARTICLE_ALIGNMENT_CONFORMING)
		{
			m_terrainParticles->setTexture(m_batchTexture.Peek());
			m_terrainParticles->setShader( m_batchShader );
			m_terrainParticles->setArrays( m_posBuffer, m_RGBABuffer, m_sizeBuffer, m_angleBuffer, pointCount );
			m_terrainParticles->setBoundingBox( m_currentBoundingBox );
			m_terrainParticles->render();
		}
		else // draw regular point group
		{
			m_pointGroup->Set_Texture(m_batchTexture.Peek());
			m_pointGroup->Set_Shader(m_batchShader);
			m_pointGroup->Set_Flag(PointGroupClass::TRANSFORM, true);
			m_pointGroup->Set_Point_Mode(PointGroupClass::QUADS);
			m_pointGroup->Set_Arrays(m_posBuffer, m_RGBABuffer, nullptr, m_sizeBuffer, m_angleBuffer, nullptr, pointCount);
			m_pointGroup->Set_Billboard(m_batchParticleAlignment == ParticleSystemInfo::PARTICLE_ALIGNMENT_BILLBOARD);
			m_pointGroup->Set_Point_Frame(0);
			m_pointGroup->Set_Texture_UV_Rects(m_uvRects);
#ifdef ZHR_USE_VULKAN
			{
				ZhrParticleHintGuard particleGuard(m_batchShaderType);
				m_pointGroup->Render(rinfo);
			}
#else
			m_pointGroup->Render(rinfo);
#endif
		}

		pointCount = 0;
	}

	m_batchTexture.Clear();
	m_batchParticleAlignment = ParticleSystemInfo::PARTICLE_ALIGNMENT_BILLBOARD;
	m_batchShader = ShaderClass();
#ifdef ZHR_USE_VULKAN
	m_batchShaderType = ParticleSystemInfo::INVALID_SHADER;
#endif
}
