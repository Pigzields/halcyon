#pragma once
#include <stdexcept>

namespace strata::poly {

struct NonFiniteLogitsError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace strata::poly
