---
doc_id: troubleshooting-performance-and-sync
title: Troubleshooting Performance and Sync
category: troubleshooting
tiers: [free, pro, enterprise]
version: "1.3"
effective_date: 2026-02-01
status: current
---

# Troubleshooting Performance and Sync

## Supported browsers and apps

- Orbitask supports the **latest two versions** of Chrome, Edge, Firefox, and Safari.
- Desktop apps are available for macOS 13 or later and Windows 10 or later.
- Mobile apps are available for iOS 17 or later and Android 12 or later.

## Orbitask is slow or won't load

1. Check status.orbitask.example for ongoing incidents.
2. Refresh the page, then try a private or incognito window. If Orbitask works there, a browser extension or cached data is likely the cause.
3. Clear the browser cache for orbitask.example, or turn off extensions one at a time (ad blockers and privacy extensions are the most common cause).
4. Make sure your network or VPN allows connections to `*.orbitask.example` on port 443.
5. Try another browser or device to narrow down the cause.

## Large projects

- Projects with more than **10,000 tasks** may load more slowly in Board and Timeline views.
- Use filters or saved views to show fewer tasks at once, and archive completed tasks regularly.
- Enterprise customers with very large projects can ask their CSM for a performance review.

## Changes not syncing between devices

- Changes normally appear on other devices within a few seconds.
- If changes don't appear, check that the device is online and signed in to the same workspace.
- In the desktop app, choose **Help > Force sync**.
- If two people edit the same field at the same time, the most recent save wins, and the earlier version is kept in the task's activity history (within the plan's history retention period).

## Information to include when contacting support

To help support investigate, include:

- The workspace ID and the link to the affected project or task
- Browser or app version and operating system
- The time the problem happened, with your time zone
- Screenshots or a short screen recording

Never include your password, 2FA codes, or API tokens in a support request. If support asks for a browser network log (HAR file), remove any sign-in or token values before sending it.
