#pragma once

#include <map>
#include <string>
#include <string_view>

#include <mlx/mlx.h>

namespace mixbench {

// All trainable tensors of a model, keyed by a dotted name such as
// `layers.3.mixer.query_weight`. An ordered map so saving, printing and
// iteration are deterministic. Names and layouts are the contract with the
// Python fixture exporter and with checkpoints.
using NamedParameters = std::map<std::string, mlx::core::array>;

// prefix + name; the prefix is written with its trailing dot, for example "layers.3.mixer.".
std::string prefixed_name(const std::string& prefix, const std::string& name);

// Looks a parameter up by its full name and checks its shape.
// Throws std::invalid_argument naming the parameter when it is missing or has another shape.
const mlx::core::array& require_parameter(const NamedParameters& parameters, std::string_view full_name,
                                          const mlx::core::Shape& expected_shape);

// Adds every parameter of `source` under `prefix` to `destination`; throws on a duplicate name.
void add_with_prefix(NamedParameters& destination, const std::string& prefix, const NamedParameters& source);

}  // namespace mixbench
