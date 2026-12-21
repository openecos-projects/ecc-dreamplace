/**
 * @file   adjust_node_area_cuda.cpp
 * @author Zixuan Jiang, Jiaqi Gu, Yibo Lin
 * @date   Dec 2019
 * @brief  Adjust cell area according to congestion map.
 */

#include "utility/src/torch.h"
#include "utility/src/utils.h"

DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
int computeInstanceRoutabilityOptimizationMapCudaLauncher(
    const T *pos_x, const T *pos_y, const T *node_size_x, const T *node_size_y,
    const T *routing_utilization_map, T xl, T yl, T bin_size_x, T bin_size_y,
    int num_bins_x, int num_bins_y, int num_movable_nodes,
    T *instance_route_area);

template <typename T>
int computeInstanceRoutabilityOptimizationAverageMultiplierCudaLauncher(
    const T *pos_x, const T *pos_y, const T *node_size_x, const T *node_size_y,
    const T *routing_utilization_map, T xl, T yl, T bin_size_x, T bin_size_y,
    int num_bins_x, int num_bins_y, int num_movable_nodes,
    T *instance_multiplier);

at::Tensor adjust_node_area_forward(at::Tensor pos, at::Tensor node_size_x,
                                    at::Tensor node_size_y,
                                    at::Tensor routing_utilization_map,
                                    double bin_size_x, double bin_size_y,
                                    double xl, double yl, double xh, double yh,
                                    int num_movable_nodes, int num_bins_x,
                                    int num_bins_y) {
  CHECK_FLAT_CUDA(pos);
  CHECK_EVEN(pos);
  CHECK_CONTIGUOUS(pos);

  CHECK_FLAT_CUDA(node_size_x);
  CHECK_CONTIGUOUS(node_size_x);

  CHECK_FLAT_CUDA(node_size_y);
  CHECK_CONTIGUOUS(node_size_y);

  int num_nodes = pos.numel() / 2;
  at::Tensor instance_route_area =
      at::empty({num_movable_nodes}, pos.options());

  // compute routability and density optimziation instance area
  DREAMPLACE_DISPATCH_FLOATING_TYPES(
      pos, "computeInstanceRoutabilityOptimizationMapCudaLauncher", [&] {
        computeInstanceRoutabilityOptimizationMapCudaLauncher<scalar_t>(
            DREAMPLACE_TENSOR_DATA_PTR(pos, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(pos, scalar_t) + num_nodes,
            DREAMPLACE_TENSOR_DATA_PTR(node_size_x, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(node_size_y, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(routing_utilization_map, scalar_t), xl,
            yl, bin_size_x, bin_size_y, num_bins_x, num_bins_y,
            num_movable_nodes,
            DREAMPLACE_TENSOR_DATA_PTR(instance_route_area, scalar_t));
      });

  return instance_route_area;
}

at::Tensor adjust_node_area_forward_average_multiplier(
    at::Tensor pos, at::Tensor node_size_x, at::Tensor node_size_y,
    at::Tensor routing_utilization_map, double bin_size_x, double bin_size_y,
    double xl, double yl, double xh, double yh, int num_movable_nodes,
    int num_bins_x, int num_bins_y) {
  CHECK_FLAT_CUDA(pos);
  CHECK_EVEN(pos);
  CHECK_CONTIGUOUS(pos);

  CHECK_FLAT_CUDA(node_size_x);
  CHECK_CONTIGUOUS(node_size_x);

  CHECK_FLAT_CUDA(node_size_y);
  CHECK_CONTIGUOUS(node_size_y);

  CHECK_CUDA(routing_utilization_map);
  CHECK_CONTIGUOUS(routing_utilization_map);

  int num_nodes = pos.numel() / 2;
  TORCH_CHECK(num_movable_nodes >= 0 && num_nodes >= num_movable_nodes &&
                  node_size_x.numel() >= num_movable_nodes &&
                  node_size_y.numel() >= num_movable_nodes,
              "pos and node_size tensors must cover all movable nodes");
  TORCH_CHECK(num_bins_x > 0 && num_bins_y > 0 &&
                  routing_utilization_map.numel() ==
                      static_cast<int64_t>(num_bins_x) * num_bins_y,
              "routing_utilization_map must match num_bins_x * num_bins_y");
  TORCH_CHECK(routing_utilization_map.scalar_type() == pos.scalar_type() &&
                  node_size_x.scalar_type() == pos.scalar_type() &&
                  node_size_y.scalar_type() == pos.scalar_type(),
              "input tensors must have matching dtype");

  at::Tensor instance_multiplier =
      at::empty({num_movable_nodes}, pos.options());
  if (num_movable_nodes == 0) {
    return instance_multiplier;
  }

  DREAMPLACE_DISPATCH_FLOATING_TYPES(
      pos,
      "computeInstanceRoutabilityOptimizationAverageMultiplierCudaLauncher",
      [&] {
        computeInstanceRoutabilityOptimizationAverageMultiplierCudaLauncher<
            scalar_t>(
            DREAMPLACE_TENSOR_DATA_PTR(pos, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(pos, scalar_t) + num_nodes,
            DREAMPLACE_TENSOR_DATA_PTR(node_size_x, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(node_size_y, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(routing_utilization_map, scalar_t), xl,
            yl, bin_size_x, bin_size_y, num_bins_x, num_bins_y,
            num_movable_nodes,
            DREAMPLACE_TENSOR_DATA_PTR(instance_multiplier, scalar_t));
      });

  return instance_multiplier;
}

DREAMPLACE_END_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &DREAMPLACE_NAMESPACE::adjust_node_area_forward,
        "Compute adjusted area for routability optimization (CUDA)");
  m.def("forward_average_multiplier",
        &DREAMPLACE_NAMESPACE::adjust_node_area_forward_average_multiplier,
        "Compute overlap-averaged routability multiplier on a footprint (CUDA)");
}
