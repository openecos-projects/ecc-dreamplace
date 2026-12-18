/**
 * @file   bin_assignment.h
 * @author Yibo Lin
 * @date   Oct 2018
 */

#ifndef DREAMPLACE_BIN_ASSIGNMENT_H
#define DREAMPLACE_BIN_ASSIGNMENT_H

#include <algorithm>
#include <cmath>
#include <vector>
#include "blank.h"
#include "utility/src/utils.h"

DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
void distributeCells2BinsCPU(const LegalizationDB<T>& db, const T* x,
                             const T* y, const T* node_size_x,
                             const T* node_size_y, T bin_size_x, T bin_size_y,
                             T xl, T yl, T xh, T yh, int num_bins_x,
                             int num_bins_y, int num_nodes,
                             int num_movable_nodes,
                             std::vector<std::vector<int> >& bin_cells) {
  // do not handle large macros
  // one cell cannot be distributed to one bin
  for (int i = 0; i < num_movable_nodes; i += 1) {
    if (!db.is_dummy_fixed(i)) {
      int bin_id_x = (x[i] + node_size_x[i] / 2 - xl) / bin_size_x;
      int bin_id_y = (y[i] + node_size_y[i] / 2 - yl) / bin_size_y;

      bin_id_x = std::min(std::max(bin_id_x, 0), num_bins_x - 1);
      bin_id_y = std::min(std::max(bin_id_y, 0), num_bins_y - 1);

      int bin_id = bin_id_x * num_bins_y + bin_id_y;

      bin_cells[bin_id].push_back(i);
    }
  }
}

template <typename T>
void distributeFixedCells2BinsCPU(const LegalizationDB<T>& db, const T* x,
                                  const T* y, const T* node_size_x,
                                  const T* node_size_y, T bin_size_x,
                                  T bin_size_y, T xl, T yl, T xh, T yh,
                                  int num_bins_x, int num_bins_y, int num_nodes,
                                  int num_movable_nodes,
                                  std::vector<std::vector<int> >& bin_cells) {
  // one cell can be assigned to multiple bins
  for (int i = 0; i < num_nodes; i += 1) {
    if (db.is_dummy_fixed(i) || i >= num_movable_nodes) {
      int node_id = i;
      int bin_id_xl = std::max((int)floorDiv(x[node_id] - xl, bin_size_x, (T)0), 0);
      int bin_id_xh = std::min(
          (int)ceilDiv((x[node_id] + node_size_x[node_id] - xl), bin_size_x, (T)0),
          num_bins_x);
      int bin_id_yl = std::max((int)floorDiv(y[node_id] - yl, bin_size_y, (T)0), 0);
      int bin_id_yh = std::min(
          (int)ceilDiv((y[node_id] + node_size_y[node_id] - yl), bin_size_y, (T)0),
          num_bins_y);

      for (int bin_id_x = bin_id_xl; bin_id_x < bin_id_xh; ++bin_id_x) {
        for (int bin_id_y = bin_id_yl; bin_id_y < bin_id_yh; ++bin_id_y) {
          int bin_id = bin_id_x * num_bins_y + bin_id_y;

          bin_cells[bin_id].push_back(node_id);
        }
      }
    }
  }
}

template <typename T>
void distributeBlanks2BinsCPU(
    const T* x, const T* y, const T* node_size_x, const T* node_size_y,
    const std::vector<std::vector<int> >& bin_fixed_cells, T bin_size_x,
    T bin_size_y, T blank_bin_size_y, T xl, T yl, T xh, T yh, T site_width,
    T row_height, int num_bins_x, int num_bins_y, int blank_num_bins_y,
    std::vector<std::vector<Blank<T> > >& bin_blanks) {
  const int rows_per_bin = roundDiv(bin_size_y, blank_bin_size_y);
  for (int i = 0; i < num_bins_x * num_bins_y; ++i) {
    const int bin_x = i / num_bins_y;
    const int row_begin = (i % num_bins_y) * rows_per_bin;
    const int row_end = std::min(row_begin + rows_per_bin, blank_num_bins_y);
    const int base = bin_x * blank_num_bins_y;
    const T left = xl + bin_x * bin_size_x;
    const T right = std::min(left + bin_size_x, xh);
    const T start = xl + floorDiv(left - xl, site_width) * site_width;
    const T stop = xl + floorDiv(right - xl, site_width) * site_width;
    for (int row = row_begin; row < row_end; ++row) {
      const T bottom = yl + row * blank_bin_size_y;
      const T top = std::min(bottom + blank_bin_size_y, yh);
      for (T by = bottom; by < top; by += row_height) {
        bin_blanks.at(base + row).push_back({start, by, stop, by + row_height});
      }
    }

    // Clip only rows touched by each obstacle. Keep the neighboring rows in
    // the candidate range so a small overhang survives row-index rounding.
    for (int id : bin_fixed_cells.at(i)) {
      const T node_left = x[id];
      const T node_right = node_left + node_size_x[id];
      const T bottom = y[id];
      const T top = bottom + node_size_y[id];
      const int first = std::max(
          row_begin, static_cast<int>(std::floor((bottom - yl) / blank_bin_size_y)) - 1);
      const int end = std::min(
          row_end, static_cast<int>(std::ceil((top - yl) / blank_bin_size_y)) + 1);
      const T blocked_left = xl + floorDiv(node_left - xl, site_width) * site_width;
      const T blocked_right =
          xl + ceilDiv(node_right - xl, site_width) * site_width;
      for (int row = first; row < end; ++row) {
        auto& blanks = bin_blanks.at(base + row);
        if (blanks.empty()) continue;
        const T row_y = yl + row * blank_bin_size_y;
        if (top <= row_y || bottom >= row_y + blank_bin_size_y) continue;

        // New pieces cannot overlap this obstacle. Defer ordering to the
        // final sort, and recheck the swapped-in element after erasure.
        for (size_t j = 0; j < blanks.size();) {
          auto& blank = blanks[j];
          if (top <= blank.yl || bottom >= blank.yh ||
              node_right <= blank.xl || node_left >= blank.xh) {
            ++j;
            continue;
          }
          if (node_left <= blank.xl && node_right >= blank.xh) {
            blank = blanks.back();
            blanks.pop_back();
            continue;
          }
          if (node_left <= blank.xl) {
            blank.xl = blocked_right;
          } else if (node_right >= blank.xh) {
            blank.xh = blocked_left;
          } else {
            Blank<T> remainder = blank;
            blank.xh = blocked_left;
            remainder.xl = blocked_right;
            blanks.push_back(remainder);
          }
          ++j;
        }
      }
    }
  }

  for (auto& blanks : bin_blanks) {
    std::sort(blanks.begin(), blanks.end(), [](const Blank<T>& a, const Blank<T>& b) {
      return a.yl < b.yl || (a.yl == b.yl && a.xl < b.xl);
    });
  }
}

template <typename T>
void computeBinCapacityCPU(
    const T* x, const T* y, const T* node_size_x, const T* node_size_y,
    const std::vector<std::vector<int> >& bin_fixed_cells, T bin_size_x,
    T bin_size_y, T xl, T yl, T xh, T yh, T site_width, T row_height,
    int num_bins_x, int num_bins_y, int* bin_capacities) {
  for (int i = 0; i < num_bins_x * num_bins_y; i += 1) {
    int bin_id_x = i / num_bins_y;
    int bin_id_y = i - bin_id_x * num_bins_y;
    T bin_xl = xl + bin_id_x * bin_size_x;
    T bin_xh = std::min(bin_xl + bin_size_x, xh);
    T bin_yl = yl + bin_id_y * bin_size_y;
    T bin_yh = std::min(bin_yl + bin_size_y, yh);

    T capacity = (bin_xh - bin_xl) * (bin_yh - bin_yl);

    const std::vector<int>& cells = bin_fixed_cells[i];

    for (unsigned int ci = 0; ci < cells.size(); ++ci) {
      int node_id = cells[ci];
      T node_xl = x[node_id];
      T node_yl = y[node_id];
      T node_xh = node_xl + node_size_x[node_id];
      T node_yh = node_yl + node_size_y[node_id];

      T overlap =
          std::max(std::min(bin_xh, node_xh) - std::max(bin_xl, node_xl),
                   (T)0) *
          std::max(std::min(bin_yh, node_yh) - std::max(bin_yl, node_yl), (T)0);
      capacity -= overlap;
    }
    bin_capacities[i] = ceilDiv(capacity, (site_width * row_height));
  }
}

DREAMPLACE_END_NAMESPACE

#endif
