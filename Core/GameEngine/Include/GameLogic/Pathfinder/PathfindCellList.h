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

#pragma once

#include <cstdint>

class PathfindCell;
class PathfindCellInfo;

// TheSuperHackers @info The PathfindCellList class acts as a new management class for the pathfindcell open and closed lists
class PathfindCellList
{
	friend class PathfindCell;

public:
	PathfindCellList() : m_head(nullptr), m_tail(nullptr) {}

#if RETAIL_COMPATIBLE_PATHFINDING
	void reset(PathfindCell* newHead = nullptr) { m_head = newHead; m_tail = nullptr; }
#else
	void reset() { m_head = nullptr; m_tail = nullptr; }
#endif

	PathfindCell* getHead() const { return m_head; }

	Bool empty() const { return m_head == nullptr; }

protected:
	PathfindCell* m_head;
	PathfindCell* m_tail;
};

// The fixed-mode open list is still linked in pop order. Indexing the last
// entry of each occupied cost lets insertion preserve FIFO ties without a scan.
class PathfindOpenList : public PathfindCellList
{
	friend class PathfindCell;

public:
	void reset();
#if RETAIL_COMPATIBLE_PATHFINDING
	void reset(PathfindCell* newHead) { reset(); PathfindCellList::reset(newHead); }
#endif

private:
	static constexpr unsigned BITS_PER_MASK = 64;
	static constexpr unsigned COST_COUNT = 1u << 16;
	static constexpr unsigned COST_MASK_COUNT = COST_COUNT / BITS_PER_MASK;
	static constexpr unsigned GROUP_COUNT = COST_MASK_COUNT / BITS_PER_MASK;

	PathfindCellInfo* findPredecessor(unsigned cost) const;
	void insert(PathfindCellInfo* info);
	void removeFromIndex(const PathfindCellInfo* info);

	PathfindCellInfo* m_bucketTails[COST_COUNT]; // Read only for occupied costs.
	std::uint64_t m_costMasks[COST_MASK_COUNT] = {};
	std::uint64_t m_groupMasks[GROUP_COUNT] = {};
	std::uint64_t m_nonEmptyGroups = 0;
};
