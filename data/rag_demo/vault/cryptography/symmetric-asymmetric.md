---
id: cryptography-symmetric-asymmetric
title: "Symmetric and Public-Key Cryptography"
category: cryptography
tags:
  - cryptography
  - encryption
  - keys
source: "Original educational summary"
references:
  - "NIST SP 800-57 Part 1 Rev. 5"
reviewed: 2026-11-30
---

# Symmetric and Public-Key Cryptography

## Overview

Symmetric cryptography uses shared secret keys for operations such as bulk encryption. Public-key cryptography uses related public and private keys for key establishment or digital signatures.

## How it works

Protocols commonly combine methods: public-key techniques authenticate or establish a session key, then efficient symmetric algorithms protect application data. Security depends on algorithm choice, key lifecycle, implementation, and protocol configuration.

## Operational use and limitations

Use maintained libraries and protocol implementations rather than designing cryptography. Protect, rotate, back up, and revoke keys according to their purpose and exposure.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.