"""Materialize an immutable Git snapshot, sharing identical files with a prior task snapshot."""
from pathlib import Path
import os,sys,tarfile
archive,destination,previous=map(Path,sys.argv[1:])
destination.mkdir()
linked=written=0
with tarfile.open(archive) as tar:
    for member in tar.getmembers():
        target=destination/member.name
        assert target.resolve().is_relative_to(destination.resolve())
        if member.isdir():
            target.mkdir(parents=True,exist_ok=True)
        elif member.isfile():
            data=tar.extractfile(member).read()
            target.parent.mkdir(parents=True,exist_ok=True)
            prior=previous/member.name
            if prior.is_file() and not prior.is_symlink() and prior.read_bytes()==data:
                os.link(prior,target);linked+=1
            else:
                target.write_bytes(data);target.chmod(member.mode);written+=1
        else:
            tar.extract(member,destination,filter='data')
print({'identical_files_shared':linked,'files_written':written})
