// H-JEPA hierarchies: naming shared by the loader check, the graphs and the planner.
#pragma once

#include <string>

// Prefix of a level's tensors; levels are 1-based.
inline std::string jepa_hjepa_prefix(int level) { return "lvl." + std::to_string(level) + "."; }
