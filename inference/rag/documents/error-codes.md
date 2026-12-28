# Error Codes

## KS-101

The agent cannot reach the server. Check that both are on the same network, or that remote access is switched on. The agent tries again every five minutes and needs no action once the connection returns.

## KS-107

The pairing code was rejected. It has expired or was already used. Generate a new one from the Devices page.

## KS-204

A drive reported unreadable sectors. The data is still safe thanks to the other drives, but order a replacement now. The error clears after the drive is replaced.

## KS-207

The server is out of space: less than 3% is free. New backups are refused until space is available. Shorten the retention settings, or install larger drives.

## KS-310

A file could not be read because another program had locked it. The agent takes a snapshot and tries again at the next backup. If the same file fails for more than a week, exclude it or close the program that holds it.

## KS-315

The checksum of a stored block did not match. The server repairs the block from the other drives and logs the event. Contact support if you see this code more than three times in a month, because it can point to faulty memory.

## KS-402

The licence could not be checked for 14 days in a row. Backups continue, but restores to a new computer are blocked until the server can reach the licence service again.
