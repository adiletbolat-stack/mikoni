---
id: cryptography-digital-signatures
title: "Digital Signatures"
category: cryptography
tags:
  - digital-signatures
  - integrity
  - authentication
source: "Original educational summary"
references:
  - "NIST FIPS 186-5"
reviewed: 2026-11-30
---

# Digital Signatures

## Overview

A digital signature uses a private key to sign data and a public key to verify the signature. Verification can show that data matches a signature and key, subject to trust in the key binding and signing process.

## How it works

Signatures support integrity and origin authentication; they do not encrypt the signed content. A valid signature does not prove that the content is safe or truthful.

## Operational use and limitations

Validate the signer identity, certificate status, algorithm, and signed content. Protect private signing keys and define revocation and rotation procedures.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.