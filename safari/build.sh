#!/bin/zsh
# Builds the Safari Web Extension: stages extension/dist-safari, then builds and signs the
# containing macOS app (WebGPU VSR.app) into safari/build/.
#
#   zsh safari/build.sh            # build only
#   zsh safari/build.sh --install  # also copy the app to ~/Applications and launch it once
#   zsh safari/build.sh --dmg      # also package safari/build/WebGPU-VSR-<version>-macOS-Safari.dmg
#
# Signing: the app is signed with an "Apple Development" certificate from the login keychain
# (manual signing, no provisioning profile needed for a sandboxed macOS app). Set
# DEVELOPMENT_TEAM to choose the team; by default it is read from the certificate. Without a
# certificate, set ADHOC=1 to sign to run locally; Safari then loads the extension only with
# Develop > Developer Settings > "Allow unsigned extensions" turned on.
set -euo pipefail

ROOT=${0:A:h:h}
PROJECT="$ROOT/safari/WebGPU VSR/WebGPU VSR.xcodeproj"
DERIVED="$ROOT/safari/build/DerivedData"
APP_NAME="WebGPU VSR.app"

(cd "$ROOT/extension" && npm run build:safari)

signing=()
if [[ "${ADHOC:-0}" == 1 ]]; then
  signing=(CODE_SIGN_STYLE=Manual CODE_SIGN_IDENTITY=- DEVELOPMENT_TEAM=)
else
  team=${DEVELOPMENT_TEAM:-}
  if [[ -z "$team" ]]; then
    team=$(security find-certificate -c "Apple Development" -p 2>/dev/null \
      | openssl x509 -noout -subject 2>/dev/null | sed -nE 's/.*OU ?= ?([A-Z0-9]+).*/\1/p' | head -1)
  fi
  if [[ -z "$team" ]]; then
    print -u2 "No Apple Development certificate found: set DEVELOPMENT_TEAM, or ADHOC=1 to sign to run locally."
    exit 1
  fi
  signing=(CODE_SIGN_STYLE=Manual "CODE_SIGN_IDENTITY=Apple Development" "DEVELOPMENT_TEAM=$team")
fi

# The app's version follows the extension's manifest.
version=$(node -p "require('$ROOT/extension/manifest.json').version")

xcodebuild -project "$PROJECT" -scheme "WebGPU VSR" -configuration Release \
  -destination "generic/platform=macOS" -derivedDataPath "$DERIVED" "${signing[@]}" \
  "MARKETING_VERSION=$version" -quiet build

APP="$DERIVED/Build/Products/Release/$APP_NAME"
rm -rf "$ROOT/safari/build/$APP_NAME"
ditto "$APP" "$ROOT/safari/build/$APP_NAME"
codesign --verify --deep --strict "$ROOT/safari/build/$APP_NAME"
print "Built safari/build/$APP_NAME"

do_install=0
do_dmg=0
for arg in "$@"; do
  case "$arg" in
    --install) do_install=1 ;;
    --dmg) do_dmg=1 ;;
    *)
      print -u2 "Unknown option: $arg (expected --install or --dmg)"
      exit 2
      ;;
  esac
done

if (( do_dmg )); then
  DMG_NAME="WebGPU-VSR-${version}-macOS-Safari.dmg"
  DMG_PATH="$ROOT/safari/build/$DMG_NAME"
  DMG_STAGE="$ROOT/safari/build/dmg-stage"
  rm -rf "$DMG_STAGE" "$DMG_PATH"
  mkdir -p "$DMG_STAGE"
  ditto "$ROOT/safari/build/$APP_NAME" "$DMG_STAGE/$APP_NAME"
  ln -s /Applications "$DMG_STAGE/Applications"
  hdiutil create -volname "WebGPU VSR $version" -srcfolder "$DMG_STAGE" -ov -format UDZO -imagekey zlib-level=9 "$DMG_PATH" >/dev/null
  hdiutil verify "$DMG_PATH" >/dev/null
  rm -rf "$DMG_STAGE"
  print "Packaged $DMG_PATH"
fi

if (( do_install )); then
  mkdir -p "$HOME/Applications"
  rm -rf "$HOME/Applications/$APP_NAME"
  ditto "$APP" "$HOME/Applications/$APP_NAME"
  # Launching the containing app once registers the extension with Safari.
  open "$HOME/Applications/$APP_NAME"
  print "Installed ~/Applications/$APP_NAME; enable it in Safari > Settings > Extensions."
fi
