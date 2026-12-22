#!/bin/zsh
# (re)compile les outils de mesure contre la bibliothèque du moment
cd ${0:A:h}/..; FW=($(grep -o '\-framework [A-Za-z]*' Makefile | sort -u)); F=(-std=c++20 -O2 -Iruntime -mmacosx-version-min=26.4 -fobjc-arc)
xcrun -sdk macosx clang++ $F dev/nano_kl.mm build/engine/libsplash.a $FW -o build/nano_kl2 &
xcrun -sdk macosx clang++ $F -DSPLASH_BACKEND_INSTRUMENTATION dev/nano_profile.mm runtime/metal/MetalBackend.mm build/engine/libsplash.a $FW -o build/nano_profile & wait
