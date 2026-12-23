"""Indoor search and rescue with SLAM.

* :mod:`.frontier` -- frontier exploration on an occupancy grid: where to drive next.
* :mod:`.standin` -- a 2-D stand-in for the simulator (a floor plan and a range sensor), to test the above.
* :mod:`.building` -- the floors of the stand-in as boxes, for the simulator.
* :mod:`.goals` -- places to start from and to go to, and the way between them, for the training.
* :mod:`.lidar_log` -- the recorded drives the C++ SLAM is tested on.
* :mod:`.isaac` -- the building and the training task in Isaac Lab. Only this one needs it.
"""
