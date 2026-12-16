# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""gpusim2grid's Python tests: one package per topic, shared code in ``helpers/`` (a test
module never imports another test module or ``conftest``)."""

import pytest

# The helpers assert too: rewrite them like the tests, for pytest's detailed messages. This
# package is imported before its conftest and any test, so before the helpers.
pytest.register_assert_rewrite("tests.python.helpers")
