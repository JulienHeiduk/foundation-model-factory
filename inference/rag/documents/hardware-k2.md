# Kestrel K2 Hardware Guide

## Overview

The Kestrel K2 is a two-bay backup server for homes and small offices. It is a fanless box the size of a thick paperback and is meant to sit on a shelf next to the router.

## Drives

The K2 holds two 3.5-inch drives of up to 18 TB each. The two drives always mirror each other, so usable capacity equals the size of the smaller drive. Drives can only be replaced while the unit is powered off.

## Network

The K2 has a single 2.5 gigabit Ethernet port. There is no Wi-Fi. The unit asks the router for an address at startup and advertises itself on the local network as `kestrel.local`.

## Power and noise

Consumption is 9 watts at idle and 21 watts during a backup. With no fan, the only sound is the drives themselves, measured at 19 decibels from one metre.

## Status light

The front light is solid green when the unit is healthy, pulses blue while a backup is running, and turns amber when a drive needs attention. A red light means the unit has stopped accepting backups.

## Factory reset

Hold the recessed button on the back for 12 seconds until the light flashes white. Settings and user accounts are erased. Backup data on the drives is kept.
