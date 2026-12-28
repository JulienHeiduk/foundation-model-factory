# Kestrel K4 Hardware Guide

## Overview

The Kestrel K4 is a four-bay backup server for teams. It fits in a standard rack with the optional rail kit, or stands on a desk.

## Drives

The K4 holds four 3.5-inch drives of up to 24 TB each. Capacity equivalent to one drive is reserved for parity, so any single drive can fail without data loss. Drives are hot-swappable: pull the failed one and insert the replacement while the unit is running.

## Network

The K4 has two 10 gigabit Ethernet ports. They can be bonded for throughput, or connected to separate switches so that one can fail.

## Power and noise

Consumption is 34 watts at idle and 78 watts during a backup. Two fans adjust to temperature and are measured at 31 decibels from one metre under load.

## Rebuild time

After a drive is replaced, the array rebuilds in the background at roughly 1 TB every 100 minutes. Backups continue during a rebuild but run about 40% slower.

## Factory reset

Open the front panel and hold the reset button for 20 seconds until all four drive lights flash. Settings, user accounts and all backup data are erased.
