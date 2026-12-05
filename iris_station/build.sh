#!/bin/sh
# Builds build/iris-station.apk with the SDK in ~/homelab/android-build.
# No Gradle: one activity and one receiver do not need a build system.
set -eu
cd "$(dirname "$0")"

TOOLS=$HOME/homelab/android-build
SDK=$TOOLS/sdk
BT=$(ls -d "$SDK"/build-tools/* | sort -V | tail -1)
JAR=$(ls -d "$SDK"/platforms/android-* | sort -V | tail -1)/android.jar
export JAVA_HOME=$TOOLS/jdk
export PATH=$JAVA_HOME/bin:$PATH
KEY=$TOOLS/station.keystore
PASS=$TOOLS/station.keystore.pass

if [ ! -f "$KEY" ]; then
    (umask 077; head -c 24 /dev/urandom | base64 > "$PASS")
    keytool -genkeypair -keystore "$KEY" -storepass:file "$PASS" -alias station \
        -keyalg RSA -keysize 3072 -validity 36500 -dname "CN=Iris station" >/dev/null 2>&1
    chmod 600 "$KEY"
fi

rm -rf build
mkdir -p build/classes build/dex build/gen
"$BT/aapt2" compile --dir res -o build/res.zip
"$BT/aapt2" link -I "$JAR" --manifest AndroidManifest.xml --min-sdk-version 29 \
    --target-sdk-version 30 --java build/gen -o build/unsigned.apk build/res.zip
javac -Xlint:-options --release 11 -classpath "$JAR" -d build/classes \
    $(find build/gen src -name '*.java')
"$BT/d8" --min-api 29 --lib "$JAR" --output build/dex $(find build/classes -name '*.class')
python3 - <<'EOF'
import zipfile
with zipfile.ZipFile("build/unsigned.apk", "a", zipfile.ZIP_DEFLATED) as apk:
    apk.write("build/dex/classes.dex", "classes.dex")
EOF
"$BT/zipalign" -f 4 build/unsigned.apk build/aligned.apk
"$BT/apksigner" sign --ks "$KEY" --ks-pass "file:$PASS" --out build/iris-station.apk build/aligned.apk
"$BT/apksigner" verify build/iris-station.apk
echo "built build/iris-station.apk"
