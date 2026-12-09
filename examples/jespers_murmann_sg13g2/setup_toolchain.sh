#!/bin/bash
# Builds what `kit` runs with, from sources, without a package manager (macOS on Apple silicon or
# Linux on x86-64; needs a C compiler, make, bison, flex, git, curl):
#
#   $GMID_EDA/ngspice        ngspice, from the release tarball
#   $GMID_EDA/IHP-Open-PDK   the PDK's ngspice models and Verilog-A sources (a sparse clone),
#                            with the Verilog-A models compiled to OSDI by OpenVAF-reloaded
#   $GMID_VENV               Python 3.12 with numpy, scipy, matplotlib, pytest, PyMuPDF and mosplot
#   $GMID_EDA/pandoc         pandoc (make_report.py's HTML)
#   $GMID_EDA/ms-playwright  a headless Chromium for Playwright (make_report.py's PDF)
#
# GMID_EDA defaults to ~/work/eda, GMID_VENV to ~/work/gmid_venv. Steps already done are skipped.
set -euo pipefail

NGSPICE=47
OPENVAF=v24.0.2mob
PYTHON=cpython-3.12.16+20261208
PANDOC=3.14

eda=${GMID_EDA:-$HOME/work/eda}
venv=${GMID_VENV:-$HOME/work/gmid_venv}
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$eda/src"
cd "$eda"

case "$(uname -s)-$(uname -m)" in
	Darwin-arm64) openvaf_build=macos-aarch64 python_build=aarch64-apple-darwin pandoc_build=arm64-macOS.zip ;;
	Linux-x86_64) openvaf_build=linux-x86_64 python_build=x86_64-unknown-linux-gnu pandoc_build=linux-amd64.tar.gz ;;
	*) echo "no prebuilt OpenVAF-reloaded and Python for $(uname -s) $(uname -m)" >&2; exit 1 ;;
esac

fetch() {  # file url
	[ -s "src/$1" ] || curl -fsSL --retry 3 -o "src/$1" "$2"
}

if [ ! -x ngspice/bin/ngspice ]; then
	fetch "ngspice-$NGSPICE.tar.gz" "https://sourceforge.net/projects/ngspice/files/ng-spice-rework/$NGSPICE/ngspice-$NGSPICE.tar.gz/download"
	tar xzf "src/ngspice-$NGSPICE.tar.gz" -C src
	mkdir -p "src/ngspice-$NGSPICE/release"
	(
		cd "src/ngspice-$NGSPICE/release"
		# XSPICE stays on: ngspice 47 does not compile with --disable-xspice (OPT_ENH_RSHUNT)
		../configure --prefix="$eda/ngspice" --without-readline --disable-debug --without-x \
			--with-fftw3=no --disable-openmp >configure.log
		make -j4 >make.log 2>&1
		make install >install.log
	)
fi

if [ ! -d openvaf/bin ]; then
	fetch openvaf-r.tar.gz "https://github.com/OpenVAF/OpenVAF-Reloaded/releases/download/$OPENVAF/openvaf-r-$OPENVAF-$openvaf_build.tar.gz"
	mkdir -p openvaf
	tar xzf src/openvaf-r.tar.gz -C openvaf --strip-components 1
	if [ "$(uname -s)" = Darwin ]; then
		# the release's libLLVM.dylib carries a broken signature, and macOS kills the compiler
		codesign --force --sign - openvaf/lib/*.dylib openvaf/bin/openvaf-r
	fi
fi

pdk=IHP-Open-PDK/ihp-sg13g2/libs.tech
if [ ! -d IHP-Open-PDK ]; then
	git clone -q --depth 1 --filter=blob:none --sparse https://github.com/IHP-GmbH/IHP-Open-PDK.git
	git -C IHP-Open-PDK sparse-checkout set ihp-sg13g2/libs.tech/ngspice ihp-sg13g2/libs.tech/verilog-a
fi
if [ ! -s "$pdk/ngspice/osdi/psp103.osdi" ]; then
	(cd "$pdk/verilog-a" && PATH="$eda/openvaf/bin:$PATH" bash openvaf-compile-va.sh)
fi

if [ ! -x "$venv/bin/python3" ]; then
	fetch python.tar.gz "https://github.com/astral-sh/python-build-standalone/releases/download/${PYTHON#*+}/$PYTHON-$python_build-install_only_stripped.tar.gz"
	tar xzf src/python.tar.gz -C src
	src/python/bin/python3 -m venv "$venv"
	"$venv/bin/pip" -q install numpy scipy matplotlib pytest pymupdf
	"$venv/bin/pip" -q install -e "$root"
fi

if [ ! -x pandoc/bin/pandoc ]; then
	fetch "pandoc.$pandoc_build" "https://github.com/jgm/pandoc/releases/download/$PANDOC/pandoc-$PANDOC-$pandoc_build"
	rm -rf src/pandoc_unpacked && mkdir -p src/pandoc_unpacked pandoc
	case "$pandoc_build" in
		*.zip) (cd src/pandoc_unpacked && unzip -q "../pandoc.$pandoc_build") ;;
		*) tar xzf "src/pandoc.$pandoc_build" -C src/pandoc_unpacked ;;
	esac
	mv src/pandoc_unpacked/*/* pandoc/
fi

if [ ! -d ms-playwright ]; then
	"$venv/bin/pip" -q install playwright
	PLAYWRIGHT_BROWSERS_PATH="$eda/ms-playwright" "$venv/bin/python3" -m playwright install chromium-headless-shell
fi

echo "ngspice: $("$eda/ngspice/bin/ngspice" --version | grep -m1 -o 'ngspice-[0-9.]*')"
echo "OSDI models: $(ls "$pdk/ngspice/osdi" | tr '\n' ' ')"
echo "Python: $("$venv/bin/python3" -V)"
echo "pandoc: $("$eda/pandoc/bin/pandoc" --version | head -1)"
