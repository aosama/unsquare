#include "mixbench/named_parameters.hpp"

#include <stdexcept>

namespace mx = mlx::core;

namespace mixbench {

namespace {

std::string shape_text(const mx::Shape& shape) {
  std::string text = "(";
  for (std::size_t axis = 0; axis < shape.size(); ++axis) {
    text += (axis == 0 ? "" : ", ") + std::to_string(shape[axis]);
  }
  return text + ")";
}

}  // namespace

std::string prefixed_name(const std::string& prefix, const std::string& name) { return prefix + name; }

const mx::array& require_parameter(const NamedParameters& parameters, std::string_view full_name,
                                   const mx::Shape& expected_shape) {
  const std::string key(full_name);
  const auto found = parameters.find(key);
  if (found == parameters.end()) {
    throw std::invalid_argument("missing parameter '" + key + "'");
  }
  if (found->second.shape() != expected_shape) {
    throw std::invalid_argument("parameter '" + key + "' has shape " + shape_text(found->second.shape()) +
                                ", expected " + shape_text(expected_shape));
  }
  return found->second;
}

void add_with_prefix(NamedParameters& destination, const std::string& prefix, const NamedParameters& source) {
  for (const auto& [name, tensor] : source) {
    const std::string full_name = prefixed_name(prefix, name);
    if (!destination.emplace(full_name, tensor).second) {
      throw std::invalid_argument("duplicate parameter '" + full_name + "'");
    }
  }
}

}  // namespace mixbench
