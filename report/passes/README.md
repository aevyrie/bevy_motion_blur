Thumbnails for the passes figure: the `test` scene at frame 60, 2560x1440, camera blur off
(`MB_CAMBLUR=0`), default `max_blur`. `input` is the frame without blur and `gather` the final
blurred frame. `prepare` and `scatter` come from the `MB_DEBUG_VELOCITY` view, edited to write each
pixel's blur vector (prepared texture) or its neighbourhood's (scattered tile) motion; `tilemax` is
the fastest prepared vector in each 16x16 tile. Hue is direction, brightness is length over the
`max_blur` cap.
