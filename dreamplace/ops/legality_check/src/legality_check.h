/**
 * @file   legality_check.h
 * @author Yibo Lin
 * @date   Oct 2018
 */

#ifndef DREAMPLACE_LEGALITY_CHECK_H
#define DREAMPLACE_LEGALITY_CHECK_H

#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>
#include "utility/src/utils.h"

DREAMPLACE_BEGIN_NAMESPACE

/// compare nodes with x center
/// resolve ambiguity by index
template <typename T>
struct CompareByNodeXCenter {
  const T* x;
  const T* node_size_x;

  CompareByNodeXCenter(const T* xx, const T* size_x)
      : x(xx), node_size_x(size_x) {}

  bool operator()(int i, int j) const {
    T xc1 = x[i] + node_size_x[i] / 2;
    T xc2 = x[j] + node_size_x[j] / 2;
    return (xc1 < xc2) || (xc1 == xc2 && i < j);
  }
};

template <typename T>
bool boundaryCheck(const T* x, const T* y, const T* node_size_x,
                   const T* node_size_y, const T scale_factor, T xl, T yl, T xh, T yh,
                   const int num_movable_nodes) {
  // use scale factor to control the precision
  T precision = (scale_factor == 1.0) ? 1e-6 : scale_factor * 0.1;
  bool legal_flag = true;
  // check node within boundary
  for (int i = 0; i < num_movable_nodes; ++i) {
    T node_xl = x[i];
    T node_yl = y[i];
    T node_xh = node_xl + node_size_x[i];
    T node_yh = node_yl + node_size_y[i];
    if (node_xl + precision < xl || node_xh > xh + precision || node_yl + precision < yl || node_yh > yh + precision) {
      dreamplacePrint(kDEBUG, "node %d (%g, %g, %g, %g) out of boundary\n", i,
                      node_xl, node_yl, node_xh, node_yh);
      legal_flag = false;
    }
  }
  return legal_flag;
}

// Measure alignment in grid units, independent of the database scale.
constexpr double kAlignmentTolerance = 0.005;

template <typename T>
bool siteAlignmentCheck(const T* x, const T* y, T site_width, T row_height,
                        T xl, T yl, int num_movable_nodes) {
  bool legal = true;
  for (int i = 0; i < num_movable_nodes; ++i) {
    const T row = (y[i] - yl) / row_height;
    const T site = (x[i] - xl) / site_width;
    const T row_gap = std::abs(row - std::round(row));
    const T site_gap = std::abs(site - std::round(site));
    if (row_gap > kAlignmentTolerance || site_gap > kAlignmentTolerance) {
      dreamplacePrint(
          kERROR,
          "node %d (%g, %g) failed to align to row %.0f and site %.0f, "
          "row gap %g, site gap %g, precision %g\n",
          i, x[i], y[i], std::round(row), std::round(site), row_gap,
          site_gap, kAlignmentTolerance);
      legal = false;
    }
  }
  return legal;
}

template <typename T>
bool fenceRegionCheck(const T* node_size_x, const T* node_size_y,
                      const T* flat_region_boxes,
                      const int* flat_region_boxes_start,
                      const int* node2fence_region_map, const T* x, const T* y,
                      const int num_movable_nodes, const int num_regions) {
  bool legal_flag = true;
  // check fence regions
  for (int i = 0; i < num_movable_nodes; ++i) {
    T node_xl = x[i];
    T node_yl = y[i];
    T node_xh = node_xl + node_size_x[i];
    T node_yh = node_yl + node_size_y[i];

    int region_id = node2fence_region_map[i];
    if (region_id < num_regions) {
      int box_bgn = flat_region_boxes_start[region_id];
      int box_end = flat_region_boxes_start[region_id + 1];
      T node_area = (node_xh - node_xl) * (node_yh - node_yl);
      // I assume there is no overlap between boxes of a region
      // otherwise, preprocessing is required
      for (int box_id = box_bgn; box_id < box_end; ++box_id) {
        int box_offset = box_id * 4;
        T box_xl = flat_region_boxes[box_offset];
        T box_yl = flat_region_boxes[box_offset + 1];
        T box_xh = flat_region_boxes[box_offset + 2];
        T box_yh = flat_region_boxes[box_offset + 3];

        T dx = std::max(std::min(node_xh, box_xh) - std::max(node_xl, box_xl),
                        (T)0);
        T dy = std::max(std::min(node_yh, box_yh) - std::max(node_yl, box_yl),
                        (T)0);
        T overlap = dx * dy;
        if (overlap > 0) {
          node_area -= overlap;
        }
      }
      if (node_area > 0)  // not consumed by boxes within a region
      {
        dreamplacePrint(kERROR,
                        "node %d (%g, %g, %g, %g), out of fence region %d", i,
                        node_xl, node_yl, node_xh, node_yh, region_id);
        for (int box_id = box_bgn; box_id < box_end; ++box_id) {
          int box_offset = box_id * 4;
          T box_xl = flat_region_boxes[box_offset];
          T box_yl = flat_region_boxes[box_offset + 1];
          T box_xh = flat_region_boxes[box_offset + 2];
          T box_yh = flat_region_boxes[box_offset + 3];

          dreamplacePrint(kNONE, " (%g, %g, %g, %g)", box_xl, box_yl, box_xh,
                          box_yh);
        }
        dreamplacePrint(kNONE, "\n");
        legal_flag = false;
      }
    }
  }
  return legal_flag;
}

template <typename T>
bool overlapCheck(const T* node_size_x, const T* node_size_y, const T* x,
                  const T* y, T site_width, T row_height, T scale_factor, T xl,
                  T yl, T yh, int num_nodes, int num_movable_nodes) {
  bool legal_flag = true;
  int num_rows = ceilDiv(yh - yl, row_height);
  dreamplaceAssert(num_rows > 0);
  std::vector<std::vector<int> > row_nodes(num_rows);

  // general to node and fixed boxes
  auto getXL = [&](int id) { return x[id]; };
  auto getYL = [&](int id) { return y[id]; };
  auto getXH = [&](int id) { return x[id] + node_size_x[id]; };
  auto getYH = [&](int id) { return y[id] + node_size_y[id]; };
  // A sub-site or sub-row overlap can still span a full database unit.
  // Limit rounding at grid edges so it cannot hide that overlap.
  const T row_tol = std::min(T(kAlignmentTolerance), scale_factor / (2 * row_height));
  const T site_tol = std::min(T(kAlignmentTolerance), scale_factor / (2 * site_width));
  for (int id = 0; id < num_nodes; ++id) {
    const int first = floorDiv(getYL(id) - yl, row_height, row_tol);
    const int end = ceilDiv(getYH(id) - yl, row_height, row_tol);
    for (int row = std::max(first, 0); row < std::min(end, num_rows); ++row) {
      row_nodes[row].push_back(id);
    }
  }

  // sort cells within rows
  for (int i = 0; i < num_rows; ++i) {
    auto& nodes_in_row = row_nodes.at(i);
    // using left edge
    std::sort(nodes_in_row.begin(), nodes_in_row.end(),
              [&](int node_id1, int node_id2) {
                T x1 = getXL(node_id1);
                T x2 = getXL(node_id2);
                return x1 < x2 || (x1 == x2 && (node_id1 < node_id2));
              });
    // Keep the rightmost extent of consecutive fixed obstacles. A nested
    // box must not hide its enclosing box from the next movable cell.
    if (nodes_in_row.empty()) continue;
    int prev = nodes_in_row.front();
    for (size_t j = 1; j < nodes_in_row.size(); ++j) {
      const int cur = nodes_in_row[j];
      if (prev >= num_movable_nodes && cur >= num_movable_nodes) {
        if (getXH(cur) > getXH(prev)) prev = cur;
        continue;
      }
      const int prev_end = ceilDiv(getXH(prev) - xl, site_width, site_tol);
      const int cur_start = floorDiv(getXL(cur) - xl, site_width, site_tol);
      if (prev_end > cur_start) {
        dreamplacePrint(
            kERROR,
            "row %d (%g, %g), overlap node %d (%g, %g, %g, %g) with "
            "node %d (%g, %g, %g, %g), end site %d, start site %d, gap %g\n",
            i, yl + i * row_height, yl + (i + 1) * row_height, prev,
            getXL(prev), getYL(prev), getXH(prev), getYH(prev), cur,
            getXL(cur), getYL(cur), getXH(cur), getYH(cur), prev_end,
            cur_start, getXH(prev) - getXL(cur));
        legal_flag = false;
      }
      prev = cur;
    }
  }

  return legal_flag;
}

template <typename T>
bool legalityCheckKernelCPU(const T* x, const T* y, const T* node_size_x,
                            const T* node_size_y, const T* flat_region_boxes,
                            const int* flat_region_boxes_start,
                            const int* node2fence_region_map, T xl, T yl, T xh,
                            T yh, T site_width, T row_height, T scale_factor,
                            const int num_nodes,  ///< movable and fixed cells
                            const int num_movable_nodes,
                            const int num_regions) {
  bool legal_flag = true;

  // check node within boundary
  if (!boundaryCheck(x, y, node_size_x, node_size_y, scale_factor, xl, yl, xh, yh,
                     num_movable_nodes)) {
    legal_flag = false;
  }

  // check row and site alignment
  if (!siteAlignmentCheck(x, y, site_width, row_height, xl, yl,
                          num_movable_nodes)) {
    legal_flag = false;
  }

  if (!overlapCheck(node_size_x, node_size_y, x, y, site_width, row_height,
                    scale_factor, xl, yl, yh, num_nodes, num_movable_nodes)) {
    legal_flag = false;
  }

  // check fence regions
  if (!fenceRegionCheck(node_size_x, node_size_y, flat_region_boxes,
                        flat_region_boxes_start, node2fence_region_map, x, y,
                        num_movable_nodes, num_regions)) {
    legal_flag = false;
  }

  return legal_flag;
}

template <typename T>
bool legalityCheckSiteMapKernelCPU(const T* init_x, const T* init_y,
                                   const T* node_size_x, const T* node_size_y,
                                   const T* x, const T* y, T xl, T yl, T xh,
                                   T yh, T site_width, T row_height,
                                   T scale_factor, const int num_nodes,
                                   const int num_movable_nodes) {
  int num_rows = ceilDiv(yh - yl, row_height);
  int num_sites = ceilDiv(xh - xl, site_width);
  std::vector<std::vector<unsigned char> > site_map(
      num_rows, std::vector<unsigned char>(num_sites, 0));

  // fixed macros
  for (int i = num_movable_nodes; i < num_nodes; ++i) {
    T node_xl = x[i];
    T node_yl = y[i];
    T node_xh = node_xl + node_size_x[i];
    T node_yh = node_yl + node_size_y[i];

    int idxl = floorDiv(node_xl - xl, site_width);
    int idxh = ceilDiv(node_xh - xl, site_width);
    int idyl = floorDiv(node_yl - yl, row_height);
    int idyh = ceilDiv(node_yh - yl, row_height);
    idxl = std::max(idxl, 0);
    idxh = std::min(idxh, num_sites);
    idyl = std::max(idyl, 0);
    idyh = std::min(idyh, num_rows);

    for (int iy = idyl; iy < idyh; ++iy) {
      for (int ix = idxl; ix < idxh; ++ix) {
        T site_xl = xl + ix * site_width;
        T site_xh = site_xl + site_width;
        T site_yl = yl + iy * row_height;
        T site_yh = site_yl + row_height;

        if (node_xl < site_xh && node_xh > site_xl && node_yl < site_yh &&
            node_yh > site_yl)  // overlap
        {
          site_map[iy][ix] = 255;
        }
      }
    }
  }

  bool legal_flag = true;
  // movable cells
  for (int i = 0; i < num_movable_nodes; ++i) {
    T node_xl = x[i];
    T node_yl = y[i];
    T node_xh = node_xl + node_size_x[i];
    T node_yh = node_yl + node_size_y[i];

    int idxl = floorDiv(node_xl - xl, site_width);
    int idxh = ceilDiv(node_xh - xl, site_width);
    int idyl = floorDiv(node_yl - yl, row_height);
    int idyh = ceilDiv(node_yh - yl, row_height);
    idxl = std::max(idxl, 0);
    idxh = std::min(idxh, num_sites);
    idyl = std::max(idyl, 0);
    idyh = std::min(idyh, num_rows);

    for (int iy = idyl; iy < idyh; ++iy) {
      for (int ix = idxl; ix < idxh; ++ix) {
        T site_xl = xl + ix * site_width;
        T site_xh = site_xl + site_width;
        T site_yl = yl + iy * row_height;
        T site_yh = site_yl + row_height;

        if (node_xl < site_xh && node_xh > site_xl && node_yl < site_yh &&
            node_yh > site_yl)  // overlap
        {
          if (site_map[iy][ix]) {
            dreamplacePrint(kERROR,
                            "detect overlap at site (%g, %g, %g, %g) for node "
                            "%d (%g, %g, %g, %g)\n",
                            site_xl, site_yl, site_xh, site_yh, i, node_xl,
                            node_yl, node_xh, node_yh);
            legal_flag = false;
          }
          site_map[iy][ix] += 1;
        }
      }
    }
  }

  return legal_flag;
}

DREAMPLACE_END_NAMESPACE

#endif
