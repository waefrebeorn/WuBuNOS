#!/usr/bin/env python3
"""Patch a holyd-emitted Linux-syscall ELF so its entry trampoline returns
main()'s value instead of exiting via Linux syscall 60 (which can't run on
Windows via holyd_elf_run).  Turns `exit(main_ret)` into `ret` so the runner
captures the return value.  Usage: patch_exit.py in.elf out.elf"""
import struct, sys

def patch(inp, outp):
    d = bytearray(open(inp, 'rb').read())
    assert d[:4] == b'\x7fELF'
    phoff = struct.unpack('<Q', d[0x20:0x28])[0]
    phentsize = struct.unpack('<H', d[0x36:0x38])[0]
    phnum = struct.unpack('<H', d[0x38:0x3a])[0]
    entry = struct.unpack('<Q', d[0x18:0x20])[0]
    # find the PT_LOAD and the file offset of the entry
    load_off = load_vaddr = filesz = None
    for i in range(phnum):
        ph = phoff + i * phentsize
        if struct.unpack('<I', d[ph:ph+4])[0] != 1:
            continue
        load_off = struct.unpack('<Q', d[ph+8:ph+16])[0]
        load_vaddr = struct.unpack('<Q', d[ph+16:ph+24])[0]
        filesz = struct.unpack('<Q', d[ph+32:ph+40])[0]
        break
    assert load_off is not None, "no PT_LOAD"
    # code bytes as laid out in the file (offset 0..filesz within the load)
    code = bytes(d[load_off:load_off+filesz])
    # entry file offset
    ent_fo = load_off + (entry - load_vaddr)
    # pattern: mov eax,60 (b8 3c 00 00 00) ; syscall (0f 05) -- the exit after `call main`
    pat = b'\xb8\x3c\x00\x00\x00\x0f\x05'
    idx = code.find(pat, 0)
    if idx < 0:
        # maybe the exit uses a different setup; try just syscall after mov eax,60 anywhere
        idx = code.find(pat)
    assert idx >= 0, "exit(60) pattern not found"
    # replace mov eax,60; syscall (7 bytes) with ret + nops -> entry returns rax (= main's return)
    code = code[:idx] + b'\xc3' + b'\x90' * 6 + code[idx+7:]
    # write back at the same file offset
    d[load_off+idx:load_off+idx+7] = code[idx:idx+7]
    open(outp, 'wb').write(d)
    print(f"patched exit@fileoff {load_off+idx:#x} -> ret; wrote {outp}")

if __name__ == '__main__':
    patch(sys.argv[1], sys.argv[2])