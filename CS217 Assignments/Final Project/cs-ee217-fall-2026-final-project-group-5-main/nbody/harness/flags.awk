# Course-staff owned: the nightly build replaces this file with the official copy.
#
# Reads src/flags.mk and prints the nvcc options the Makefile adds for src/.
# src/flags.mk is read as data, not as make code. Only lines that set NVCCFLAGS count:
#     NVCCFLAGS := ...   or   NVCCFLAGS = ...     replace the value
#     NVCCFLAGS += ...                            append to it
# $(NVCCFLAGS) or ${NVCCFLAGS} inside a value stands for the value so far. The value
# starts as -O2 -std=c++17.
#
# These options are removed (libraries are not allowed):
#   - options that link libraries, add include paths, or pass options to the linker;
#   - options passed to the host compiler (-Xcompiler, --compiler-options), except
#     -fopenmp, -O1, -O2, -O3, -march=native and -mtune=native;
#   - anything containing characters other than letters, digits and - _ = , . : + / @ %
#   - file names given as inputs (libraries, objects, sources: .a .so .o .cu .cpp ...);
# Every removed option and ignored line is reported on standard error.

function warn(msg) { print "src/flags.mk: " msg > "/dev/stderr" }

function keep(opt) { out = out (out == "" ? "" : " ") opt }

function host(opt, val,    parts, n, j) {
    n = split(val, parts, ",")
    for (j = 1; j <= n; j++) {
        if (parts[j] in host_ok)
            keep("-Xcompiler=" parts[j])
        else if (parts[j] != "")
            warn("ignoring host compiler option " parts[j] " (allowed: " host_list ")")
    }
}

BEGIN {
    flags = "-O2 -std=c++17"
    host_list = "-fopenmp -O1 -O2 -O3 -march=native -mtune=native"
    n = split(host_list, a, " ")
    for (i = 1; i <= n; i++) host_ok[a[i]] = 1
    # Removed, with the following word when given on their own.
    blocked = "^(-l|-L|-I|-isystem|-include|--library|--include-path|--system-include|" \
              "--pre-include|-Wl|-Xlinker|--linker-options|-Xnvlink|--nvlink-options|" \
              "-ccbin|--compiler-bindir)"
    takes_value = "^(-l|-L|-I|-isystem|-include|--library|--library-path|--include-path|" \
                  "--system-include|--pre-include|-Xlinker|--linker-options|-Xnvlink|" \
                  "--nvlink-options|-ccbin|--compiler-bindir)$"
}

{
    line = $0
    start = NR
    while (line ~ /\\[ \t]*$/ && (getline nxt) > 0) {
        sub(/\\[ \t]*$/, " ", line)
        line = line nxt
    }
    sub(/#.*/, "", line)
    if (line ~ /^[ \t]*$/)
        next
    if (!match(line, /^[ \t]*NVCCFLAGS[ \t]*(\+|:|::)?=/)) {
        warn("line " start ": ignored (only NVCCFLAGS := ... and NVCCFLAGS += ... are read)")
        next
    }
    op = substr(line, RSTART, RLENGTH)
    value = substr(line, RSTART + RLENGTH)
    while ((p = index(value, "$(NVCCFLAGS)")) || (p = index(value, "${NVCCFLAGS}")))
        value = substr(value, 1, p - 1) " " flags " " substr(value, p + 12)
    flags = (op ~ /\+=$/) ? flags " " value : value
}

END {
    out = ""
    n = split(flags, w, /[ \t]+/)
    for (i = 1; i <= n; i++) {
        f = w[i]
        if (f == "")
            continue
        if (f !~ /^[-A-Za-z0-9_=,.:+\/@%]+$/) {
            warn("ignoring " f " (unsupported characters)")
            continue
        }
        if (f !~ /^-/ && f ~ /\.(a|so|o|obj|lib|cu|cpp|cc|cxx|c|ptx|cubin|fatbin)$|\.so\.[0-9.]+$/) {
            warn("ignoring " f " (input files are not allowed in NVCCFLAGS)")
            continue
        }
        if (f == "-Xcompiler" || f == "--compiler-options") {
            do i++; while (i <= n && w[i] == "")
            if (i > n)
                warn("ignoring " f " (no value)")
            else if (w[i] !~ /^[-A-Za-z0-9_=,.:+\/@%]+$/)
                warn("ignoring " f " " w[i] " (unsupported characters)")
            else
                host(f, w[i])
            continue
        }
        if (f ~ /^(-Xcompiler|--compiler-options)=/) {
            v = f
            sub(/^[^=]*=/, "", v)
            host(f, v)
            continue
        }
        if (f ~ /^(-Xcompiler|--compiler-options)/) {
            warn("ignoring " f)
            continue
        }
        if (f != "-lineinfo" && f ~ blocked) {
            if (f ~ takes_value && i < n) {
                warn("ignoring " f " " w[i + 1] " (libraries are not allowed)")
                i++
            } else {
                warn("ignoring " f " (libraries are not allowed)")
            }
            continue
        }
        keep(f)
    }
    print out
}
