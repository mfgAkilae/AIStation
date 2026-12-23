"""Checks that a release file was built by this repository's release workflow for one exact tag.

GitHub signs every release build through Sigstore. The signature arrives as a bundle next to the release files.
A replaced file, a file of another release and a build from another repository or workflow are all rejected.
Somebody who can push tags to the repository can still build a valid release.

Only public data is verified here, so the arithmetic does not need to run in constant time.
Certificate transparency timestamps are not checked.

Command line, used by the release workflow before it publishes:
    python -m ai_station.provenance v1.2.3 bundle.json FILE...
"""

from __future__ import annotations

import base64
import calendar
import hashlib
import json
import sys
import time
from pathlib import Path

REPOSITORY = "https://github.com/mfgAkilae/AIStation"
# Stays the same when a repository is renamed and changes when someone else takes over the old name.
REPOSITORY_ID = "1485300080"
WORKFLOW = f"{REPOSITORY}/.github/workflows/release.yml"
ISSUER = "https://token.actions.githubusercontent.com"
PREDICATE = "https://slsa.dev/provenance/v1"
PAYLOAD_TYPE = "application/vnd.in-toto+json"

# Public keys from Sigstore's trusted_root.json: the certificate authority "sigstore-intermediate" (valid until
# October 2031) and the transparency log rekor.sigstore.dev. The release workflow runs this check before publishing,
# so a key change at Sigstore stops a release instead of stranding installed copies.
AUTHORITY_KEY = (
    "MHYwEAYHKoZIzj0CAQYFK4EEACIDYgAE8RVS/ysH+NOvuDZyPIZtilgUF9NlarYpAd9HP1vBBH1U5CV77LSS7s0ZiH4nE7Hv7ptS"
    "6LvvR/STk798LVgMzLlJ4HeIfF3tHSaexLcYpSASr1kS0N/RgBJz/9jWCiXn"
)
LOG_KEY = (
    "MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE2G2Y+2tabdTV5BcGiBIx0a9fAFwrkBbmLSGtks4L3qX6yYY0zufBnhC8Ur/iy55G"
    "hWP/9A/bY2LhC30M9+RYtw=="
)


class ProvenanceError(RuntimeError):
    pass


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ProvenanceError(message)


# ---- ECDSA verification ----

# Object identifier of the curve: (hash, prime, a, b, order, base point)
_CURVES = {
    bytes.fromhex("2a8648ce3d030107"): (
        hashlib.sha256,
        0xffffffff00000001000000000000000000000000ffffffffffffffffffffffff,
        -3,
        0x5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b,
        0xffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551,
        (0x6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296,
         0x4fe342e2fe1a7f9b8ee7eb4a7c0f9e162bce33576b315ececbb6406837bf51f5),
    ),
    bytes.fromhex("2b81040022"): (
        hashlib.sha384,
        0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffff0000000000000000ffffffff,
        -3,
        0xb3312fa7e23ee7e4988e056be3f82d19181d9c6efe8141120314088f5013875ac656398d8a2ed19d2a85c8edd3ec2aef,
        0xffffffffffffffffffffffffffffffffffffffffffffffffc7634d81f4372ddf581a0db248b0a77aecec196accc52973,
        (0xaa87ca22be8b05378eb1c71ef320ad746e1d3b628ba79b9859f741e082542a385502f25dbf55296c3a545e3872760ab7,
         0x3617de4a96262c6f5d9e98bf9292dc29f8f41dbd289a147ce9da3113b5f0b8c00a60b1ce1d7e819d7a431d7c90ea0e5f),
    ),
}


def _add(p, q, prime: int, a: int):
    """Add two points of a curve. None is the point at infinity."""
    if p is None or q is None:
        return p or q
    (x1, y1), (x2, y2) = p, q
    if x1 == x2:
        if (y1 + y2) % prime == 0:
            return None
        slope = (3 * x1 * x1 + a) * pow(2 * y1, -1, prime)
    else:
        slope = (y2 - y1) * pow(x2 - x1, -1, prime)
    x3 = (slope * slope - x1 - x2) % prime
    return x3, (slope * (x1 - x3) - y1) % prime


def _signed(public_key: bytes, signature: bytes, message: bytes) -> bool:
    """Check a DER-encoded ECDSA signature. P-256 keys use SHA-256 and P-384 keys use SHA-384."""
    algorithm, bits = _children(public_key, _one(public_key, 0x30))
    curve = _children(public_key, algorithm)[1]
    _require(curve[0] == 0x06 and public_key[curve[1]:curve[2]] in _CURVES, "unsupported key type")
    digest, prime, a, b, order, base = _CURVES[public_key[curve[1]:curve[2]]]
    size = (prime.bit_length() + 7) // 8
    point = public_key[bits[1]:bits[2]]
    _require(bits[0] == 0x03 and len(point) == 2 + 2 * size and point[:2] == b"\x00\x04", "unsupported key encoding")
    x, y = int.from_bytes(point[2:2 + size], "big"), int.from_bytes(point[2 + size:], "big")
    _require(x < prime and y < prime and (y * y - x * x * x - a * x - b) % prime == 0, "invalid public key")

    numbers = _children(signature, _one(signature, 0x30))
    if len(numbers) != 2 or any(tag != 0x02 for tag, _, _ in numbers):
        return False
    r, s = (int.from_bytes(signature[start:end], "big", signed=True) for _, start, end in numbers)
    if not (0 < r < order and 0 < s < order):
        return False
    # Both hashes are exactly as long as the order of their curve, so nothing needs to be cut off.
    e = int.from_bytes(digest(message).digest(), "big")
    w = pow(s, -1, order)
    u, v = e * w % order, r * w % order
    points = (None, base, (x, y), _add(base, (x, y), prime, a))
    total = None
    for bit in range(order.bit_length() - 1, -1, -1):
        total = _add(total, total, prime, a)
        total = _add(total, points[(u >> bit & 1) | (v >> bit & 1) << 1], prime, a)
    return total is not None and total[0] % order == r


# ---- DER ----

def _element(data: bytes, pos: int, end: int) -> tuple[int, int, int]:
    """Tag, start and end of the content of the element at pos."""
    _require(pos + 2 <= end, "malformed certificate")
    tag, length = data[pos], data[pos + 1]
    pos += 2
    if length & 0x80:
        count = length & 0x7F
        _require(0 < count <= 4 and pos + count <= end, "malformed certificate")
        length = int.from_bytes(data[pos:pos + count], "big")
        pos += count
    _require(pos + length <= end, "malformed certificate")
    return tag, pos, pos + length


def _one(data: bytes, tag: int) -> tuple[int, int, int]:
    """The single element that fills all of data."""
    element = _element(data, 0, len(data))
    _require(element[0] == tag and element[2] == len(data), "malformed certificate")
    return element


def _children(data: bytes, parent: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    _, pos, end = parent
    found = []
    while pos < end:
        found.append(_element(data, pos, end))
        pos = found[-1][2]
    return found


class _Certificate:
    def __init__(self, der: bytes) -> None:
        outer = _one(der, 0x30)
        body, _algorithm, signature = _children(der, outer)
        self.signed_part = der[outer[1]:body[2]]
        self.signature = der[signature[1] + 1:signature[2]]
        fields = _children(der, body)
        _require(len(fields) >= 8 and fields[0][0] == 0xA0 and fields[-1][0] == 0xA3, "malformed certificate")
        self.not_before, self.not_after = (self._time(der, t) for t in _children(der, fields[4]))
        # The key is needed with its header, which ends the field before it.
        self.public_key = der[fields[5][2]:fields[6][2]]
        self.extensions: dict[bytes, bytes] = {}
        for extension in _children(der, _children(der, fields[-1])[0]):
            parts = _children(der, extension)
            oid = der[parts[0][1]:parts[0][2]]
            _require(oid not in self.extensions, "malformed certificate")
            self.extensions[oid] = der[parts[-1][1]:parts[-1][2]]

    @staticmethod
    def _time(der: bytes, element: tuple[int, int, int]) -> int:
        tag, start, end = element
        layout = {0x17: "%y%m%d%H%M%SZ", 0x18: "%Y%m%d%H%M%SZ"}[tag]
        return calendar.timegm(time.strptime(der[start:end].decode("ascii"), layout))

    def uri(self) -> str:
        """The only subject alternative name, which must be a URI."""
        value = self.extensions[bytes.fromhex("551d11")]
        names = _children(value, _one(value, 0x30))
        _require(len(names) == 1 and names[0][0] == 0x86, "unexpected certificate subject")
        return value[names[0][1]:names[0][2]].decode("ascii")

    def github(self, number: int) -> str:
        """A text field that Sigstore copies from the GitHub Actions token (1.3.6.1.4.1.57264.1.number)."""
        value = self.extensions[bytes.fromhex("2b0601040183bf3001") + bytes([number])]
        _, start, end = _one(value, 0x0C)
        return value[start:end].decode("utf-8")


# ---- Bundle ----

def _decode(text: str) -> bytes:
    return base64.b64decode(text, validate=True)


def _check_log_entry(material: dict, certificate: _Certificate, der: bytes, payload: bytes, signature: str) -> None:
    """The public log confirms when this signature existed. The certificate is only valid for ten minutes."""
    entry = material["tlogEntries"][0]
    log_key = _decode(LOG_KEY)
    statement = {
        "body": entry["canonicalizedBody"],
        "integratedTime": int(entry["integratedTime"]),
        "logID": hashlib.sha256(log_key).hexdigest(),
        "logIndex": int(entry["logIndex"]),
    }
    message = json.dumps(statement, sort_keys=True, separators=(",", ":")).encode()
    promise = _decode(entry["inclusionPromise"]["signedEntryTimestamp"])
    _require(_signed(log_key, promise, message), "the transparency log entry is not signed by Sigstore")
    _require(certificate.not_before <= statement["integratedTime"] <= certificate.not_after,
             "the signature was made outside the validity of its certificate")
    logged = json.loads(_decode(entry["canonicalizedBody"]))
    _require(logged["kind"] == "dsse", "unsupported transparency log entry")
    recorded = logged["spec"]["signatures"]
    pem = _decode(recorded[0]["verifier"]).decode("ascii")
    _require(
        len(recorded) == 1
        and recorded[0]["signature"] == signature
        and _decode("".join(line for line in pem.splitlines() if not line.startswith("-----"))) == der
        and logged["spec"]["payloadHash"] == {"algorithm": "sha256", "value": hashlib.sha256(payload).hexdigest()},
        "the transparency log entry belongs to another signature",
    )


def verify(bundle: bytes | str, tag: str, filename: str, sha256: str) -> None:
    """Raise ProvenanceError unless the release workflow built this file for this tag."""
    try:
        document = json.loads(bundle)
        material = document["verificationMaterial"]
        der = _decode(material["certificate"]["rawBytes"])
        certificate = _Certificate(der)
        _require(_signed(_decode(AUTHORITY_KEY), certificate.signature, certificate.signed_part),
                 "the certificate was not issued by Sigstore")
        _require(
            certificate.github(8) == ISSUER
            and certificate.github(12) == REPOSITORY
            and certificate.github(15) == REPOSITORY_ID,
            "it was built by another repository",
        )
        _require(certificate.uri() == f"{WORKFLOW}@refs/tags/{tag}", f"it was not built by the release of {tag}")

        envelope = document["dsseEnvelope"]
        payload = _decode(envelope["payload"])
        _require(envelope["payloadType"] == PAYLOAD_TYPE and len(envelope["signatures"]) == 1, "unsupported signature")
        signature = envelope["signatures"][0]["sig"]
        kind = PAYLOAD_TYPE.encode()
        message = b"DSSEv1 %d %b %d %b" % (len(kind), kind, len(payload), payload)
        _require(_signed(certificate.public_key, _decode(signature), message), "the signature does not match")
        _check_log_entry(material, certificate, der, payload, signature)

        statement = json.loads(payload)
        _require(statement["predicateType"] == PREDICATE, "unsupported statement")
        _require(any(s["name"] == filename and s["digest"].get("sha256") == sha256.lower()
                     for s in statement["subject"]), f"{filename} is not the file that was built")
    except ProvenanceError:
        raise
    except (LookupError, TypeError, ValueError, AttributeError, OverflowError, RecursionError) as exc:
        raise ProvenanceError("the proof of origin is damaged or in an unknown format") from exc


def main(argv: list[str]) -> int:
    tag, bundle, *files = argv
    for name in files:
        path = Path(name)
        verify(Path(bundle).read_bytes(), tag, path.name, hashlib.sha256(path.read_bytes()).hexdigest())
        print(f"{path.name}: built by the release workflow for {tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
