import runtime_bootstrap  # noqa: F401  (MUST be first: loads torch before numpy/cv2/scipy)
import pefile
pe = pefile.PE(r'C:\ProgramData\miniconda3\envs\cv\Lib\site-packages\libtorrent\__init__.cp311-win_amd64.pyd')
for entry in pe.DIRECTORY_ENTRY_IMPORT:
    print(entry.dll.decode())