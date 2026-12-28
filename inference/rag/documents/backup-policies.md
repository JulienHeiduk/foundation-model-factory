# Backup Policies

## Schedules

By default, each computer is backed up every four hours. The shortest interval you can choose is 15 minutes. A backup that is missed because the computer was asleep starts within ten minutes of it waking up.

## What is copied

Only the parts of a file that changed are sent. System folders, caches and the recycle bin are skipped. Add your own exclusions with a `.kestrelignore` file, which uses the same syntax as `.gitignore`.

## How long versions are kept

Hourly versions are kept for two days, daily versions for 30 days, and monthly versions for one year. Older versions are deleted during the nightly cleanup at 03:00, server time.

## Deleted files

When you delete a file from a computer, its last version stays on the server for 90 days. After that it cannot be recovered, by you or by our support team.

## Legal hold

An owner can place a computer under legal hold. While the hold is active nothing belonging to that computer is ever removed, whatever the retention settings say. Only the owner who placed the hold, or a second owner, can lift it.

## Bandwidth

Limit upload speed per computer from the Policies page. Limits can follow a timetable, for example 20 megabits per second in working hours and no limit at night. Restores ignore these limits.

## Restoring files

Open the server in a browser, choose a computer and a date, then download files or send them back to their original location. To restore a whole computer, create a recovery USB stick from the Devices page. The stick must be at least 8 GB.
