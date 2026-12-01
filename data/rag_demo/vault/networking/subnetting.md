---
id: networking-subnetting
title: "IP Subnets and Prefixes"
category: networking
tags:
  - ipv4
  - ipv6
  - subnetting
  - routing
source: "Original educational summary"
references:
  - "RFC 4632: CIDR"
reviewed: 2026-11-30
---

# IP Subnets and Prefixes

## Overview

A network prefix identifies the portion of an IP address used for routing. CIDR writes a prefix length after a slash, such as 192.0.2.0/24; the number states how many leading bits form the prefix.

## How it works

Routers compare destinations with prefixes and choose the most specific matching route subject to policy. A subnet mask is another representation of an IPv4 prefix; IPv6 uses the same prefix idea with 128-bit addresses.

## Operational use and limitations

Check that host address and prefix produce the intended on-link range, then inspect the gateway and routes. Overlapping prefixes or an incorrect mask can cause asymmetric or failed traffic.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.