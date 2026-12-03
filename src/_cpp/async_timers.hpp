// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// async_timers.hpp -- CudaTimer's process-wide asynchronous mode, for code that
// cannot include cuda_utils.h (the bindings). Defined in warmup.cu.

#ifndef ASYNC_TIMERS_HPP
#define ASYNC_TIMERS_HPP

void set_async_timers(bool on);   // CudaTimer::set_async_timers
bool get_async_timers();          // CudaTimer::async_timers

#endif  // ASYNC_TIMERS_HPP
