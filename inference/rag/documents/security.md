# Security

## Encryption

Files are encrypted on the computer before they are sent, with XChaCha20-Poly1305. The key is derived from the owner's passphrase and never leaves your devices. We cannot read your files and cannot reset the passphrase.

## Recovery sheet

During setup you can print a recovery sheet with 24 words. It is the only way back in if the passphrase is lost. A new sheet can be printed later, and doing so cancels the previous one.

## Sign-in

Two-factor authentication is mandatory for owners and optional for everyone else. We support authenticator apps and hardware keys. Text messages are not supported, because phone numbers can be hijacked. After five wrong passwords, an account is locked for 20 minutes.

## Remote access

Remote access is off by default. When it is on, connections go through our relay in Frankfurt, which only sees encrypted traffic. You can use your own VPN instead and leave the relay off.

## Off-site copy

The off-site copy is stored in two data centres, in Helsinki and Lyon. It holds the same encrypted blocks as your server and is updated once a day.

## Audit log

Sign-ins, restores, deletions and changes to settings are recorded. The log is kept for 400 days and can be exported as CSV by an owner or an auditor.

## Reporting a vulnerability

Write to the security team with steps to reproduce. We answer within two working days and pay between 200 and 8,000 euros depending on severity.
