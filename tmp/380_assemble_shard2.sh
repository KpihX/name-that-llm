#!/bin/bash
# Wait for the last parallel range to finish, then assemble shard 2 atomically.
cd /tmp/ntl/d04run/base || exit 1
TARGET=981793384
for i in $(seq 1 120); do
  SZ=$(stat -c %s p2_3 2>/dev/null || echo 0)
  if [ "$SZ" -ge "$TARGET" ]; then break; fi
  sleep 10
done
SZ=$(stat -c %s p2_3 2>/dev/null || echo 0)
if [ "$SZ" -lt "$TARGET" ]; then echo "p2_3 incomplete $SZ" > /tmp/ntl/d04run/shard2.done; exit 1; fi
# The live partial shard 2 holds the first 36,577,280 bytes (verified prefix).
truncate -s 36577280 model-00002-of-00008.safetensors
cat p2_0 p2_1 p2_2 p2_3 >> model-00002-of-00008.safetensors
stat -c '%s %n' model-00002-of-00008.safetensors > /tmp/ntl/d04run/shard2.done
