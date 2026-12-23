#!/bin/bash
# The picture for the two-way mirror: the garments alone on black, drawn from the user's eye point
# so they land on the reflection. A second renderer beside the normal view on the camera image:
# both run the same garment code off the same perception service, so whatever is improved in the
# camera view shows on the mirror too.
#
#   ./run_perception.sh           (once, as usual)
#   ./run_mirror_output.sh        (this; opens full screen on the display matching "screen" in config.json. Esc quits)
#
# The mirror's display size and where the camera sits on it (position and downward tilt) are
# "screen" and "camera_pose" in perception/calib/config.json. Extra arguments go to the renderer,
# e.g. -windowed -ResX=540 -ResY=960 to try it in a window.
cd "$(dirname "$0")"
UE_ROOT="${UE_ROOT:-/Users/Shared/Epic Games/UE_5.8}"
APP=unreal/Build/Mac/ReflectAR.app
if [ $# -eq 0 ]; then
    # Open full screen on the mirror's display: the screen whose size matches "screen" res_x x res_y
    # in perception/calib/config.json (in points; e.g. the Dell in portrait, 1440 x 2560).
    # Without a match it opens on the main screen; move it there yourself.
    PLACE=$(osascript -l JavaScript - "$PWD/perception/calib/config.json" <<'JS' 2>/dev/null
ObjC.import("AppKit"); ObjC.import("Foundation");
function run(argv) {
    var c = JSON.parse($.NSString.stringWithContentsOfFileEncodingError(argv[0], $.NSUTF8StringEncoding, null).js).screen;
    var all = $.NSScreen.screens, mainH = all.objectAtIndex(0).frame.size.height;
    for (var i = 0; i < all.count; i++) {
        var f = all.objectAtIndex(i).frame;
        if (f.size.width == c.res_x && f.size.height == c.res_y)   // top-left origin, y down, as Unreal wants
            return "-WinX=" + f.origin.x + " -WinY=" + (mainH - f.origin.y - f.size.height) + " -ResX=" + c.res_x + " -ResY=" + c.res_y;
    }
    return "";
}
JS
)
    if [ -n "$PLACE" ]; then echo "[mirror] opening on the mirror's display: $PLACE"
    else echo "[mirror] no display matches screen.res_x/res_y in perception/calib/config.json: opening on the main screen"; fi
    set -- -fullscreen $PLACE
fi
if [ -d "$APP" ]; then
    exec "$APP/Contents/MacOS/ReflectAR" -ReflectARMirrorOutput "$@"
fi
exec "$UE_ROOT/Engine/Binaries/Mac/UnrealEditor.app/Contents/MacOS/UnrealEditor" "$PWD/unreal/ReflectAR.uproject" \
    -game -nosplash -ReflectARMirrorOutput "$@"
