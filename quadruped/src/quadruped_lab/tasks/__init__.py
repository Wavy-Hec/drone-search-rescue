# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Importing this package registers the project's tasks with Gymnasium."""

from isaaclab_tasks.utils import import_packages

import_packages(__name__, ["utils", ".mdp"])
