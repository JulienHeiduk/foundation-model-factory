# Installation Guide

## Before you start

You need a Kestrel server, an Ethernet cable, and a computer on the same network. Check that outgoing connections on port 8443 are allowed by your firewall, because the server uses it to check its licence and download updates.

## First start

Plug in the network cable before the power cable. The first start takes about six minutes while the drives are prepared. Then open `http://kestrel.local` in a browser and create the owner account. The setup page closes for good after 60 minutes: if you miss it, restart the server to open it again.

## Installing the desktop agent

The agent is the program that sends files from a computer to the server. It runs on Windows 10 and later, macOS 13 and later, and Linux with glibc 2.31 or newer. Download it from the server's Devices page, which embeds the pairing code in the installer.

## Pairing without the installer

If you deploy the agent with your own tools, generate a code from Devices, then Add manually. A pairing code is eight characters long and expires after 15 minutes.

## Moving to a new server

Connect both servers to the same network, open Settings, then Migrate on the new one, and enter the owner password of the old one. Agents follow automatically and do not need to be paired again. Keep the old server switched on until the page reports that the migration is complete.
