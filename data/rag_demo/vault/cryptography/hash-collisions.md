---
id: cryptography-hash-collisions
title: "Hash Collisions and Collision Resistance"
category: cryptography
tags:
  - hashing
  - collisions
  - cryptanalysis
source: "Original educational summary"
references:
  - "NIST FIPS 180-4"
reviewed: 2026-11-30
---

# Hash Collisions and Collision Resistance

## Overview

A collision is a pair of distinct inputs that produce the same hash digest. Collision resistance means finding such a pair should be computationally infeasible for a secure function.

## How it works

For an n-bit ideal hash, generic collision search takes roughly 2^(n/2) work due to the birthday effect. A broken collision property can undermine signatures or content identity that relies on the hash.

## Operational use and limitations

Use current approved algorithms and avoid legacy MD5 or SHA-1 for collision-sensitive security. A theoretical collision does not automatically permit a practical attack; evaluate the protocol and attacker control over inputs.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.