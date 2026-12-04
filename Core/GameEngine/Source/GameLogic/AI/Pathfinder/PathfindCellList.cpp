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

#include "PreRTS.h"
#include "GameLogic/Pathfinder/PathfindCell.h"
#include "GameLogic/Pathfinder/PathfindCellList.h"

#include <bit>

namespace
{
constexpr std::uint64_t costBit(unsigned index)
{
	return std::uint64_t{1} << (index % 64);
}

constexpr std::uint64_t throughBit(unsigned index)
{
	const auto bit = costBit(index);
	return bit | (bit - 1);
}

unsigned lastBit(std::uint64_t mask)
{
	return 63 - std::countl_zero(mask);
}
}

PathfindCellInfo* PathfindOpenList::findPredecessor(unsigned cost) const
{
	if (!m_head || cost < m_head->m_info->m_openCost) {
		return nullptr;
	}
	if (cost >= m_tail->m_info->m_openCost) {
		return m_tail->m_info;
	}

	unsigned word = cost / BITS_PER_MASK;
	auto costs = m_costMasks[word] & throughBit(cost);
	if (!costs) {
		unsigned group = word / BITS_PER_MASK;
		auto words = m_groupMasks[group] & (costBit(word) - 1);
		if (!words) {
			// The head check above guarantees an earlier occupied cost.
			group = lastBit(m_nonEmptyGroups & (costBit(group) - 1));
			words = m_groupMasks[group];
		}
		word = group * BITS_PER_MASK + lastBit(words);
		costs = m_costMasks[word];
	}
	return m_bucketTails[word * BITS_PER_MASK + lastBit(costs)];
}

void PathfindOpenList::insert(PathfindCellInfo* info)
{
	const unsigned cost = info->m_totalCost;
	auto* prev = findPredecessor(cost);
	auto* next = prev ? prev->m_nextOpen : (m_head ? m_head->m_info : nullptr);

	info->m_openCost = cost;
	info->m_open = true;
	info->m_prevOpen = prev;
	info->m_nextOpen = next;
	if (prev) {
		prev->m_nextOpen = info;
	} else {
		m_head = info->m_cell;
	}
	if (next) {
		next->m_prevOpen = info;
	} else {
		m_tail = info->m_cell;
	}

	m_bucketTails[cost] = info;
	if (!prev || prev->m_openCost != cost) {
		const unsigned word = cost / BITS_PER_MASK;
		const unsigned group = word / BITS_PER_MASK;
		m_costMasks[word] |= costBit(cost);
		m_groupMasks[group] |= costBit(word);
		m_nonEmptyGroups |= costBit(group);
	}
}

void PathfindOpenList::removeFromIndex(const PathfindCellInfo* info)
{
	const unsigned cost = info->m_openCost;
	if (m_bucketTails[cost] != info) {
		return;
	}

	auto* prev = info->m_prevOpen;
	if (prev && prev->m_openCost == cost) {
		m_bucketTails[cost] = prev;
		return;
	}

	const unsigned word = cost / BITS_PER_MASK;
	auto& costs = m_costMasks[word];
	costs &= ~costBit(cost);
	if (!costs) {
		const unsigned group = word / BITS_PER_MASK;
		auto& words = m_groupMasks[group];
		words &= ~costBit(word);
		if (!words) {
			m_nonEmptyGroups &= ~costBit(group);
		}
	}
}

void PathfindOpenList::reset()
{
	// Bulk release already walks the linked list in pop order. Clear only
	// the index words that could still refer to released cells.
	while (m_nonEmptyGroups) {
		const unsigned group = std::countr_zero(m_nonEmptyGroups);
		auto& words = m_groupMasks[group];
		while (words) {
			m_costMasks[group * BITS_PER_MASK + std::countr_zero(words)] = 0;
			words &= words - 1;
		}
		m_nonEmptyGroups &= m_nonEmptyGroups - 1;
	}
	PathfindCellList::reset();
}
