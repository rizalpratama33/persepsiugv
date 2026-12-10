"""
Pembacaan parameter algoritma dari dict YAML (``frustum.*``, ``selection.*``, ``distance.*``).

Kunci yang tidak dikenal ditolak (ValueError), sehingga salah ketik di YAML
membuat objek PROCESSING_FAILED dengan pesan jelas, bukan diam-diam memakai default.
Tipe mengikuti tipe nilai default: bool, int, float, atau str.
"""
from typing import Any, Dict


def read_params(section: str, params: Dict[str, Any],
                defaults: Dict[str, Any]) -> Dict[str, Any]:
    """
    Gabungkan params dengan defaults dan periksa tipenya.

    Input
        section  : nama blok YAML, untuk pesan error (mis. 'frustum').
        params   : dict dari YAML (boleh kosong).
        defaults : dict {nama: nilai default}.

    Output
        dict berisi semua kunci defaults, dengan nilai dari params bila ada.
    """
    unknown = set(params) - set(defaults)
    if unknown:
        raise ValueError(f'parameter {section} tidak dikenal: {sorted(unknown)} '
                         f'(yang dikenal: {sorted(defaults)})')
    out = {}
    for key, default in defaults.items():
        value = params.get(key, default)
        name = f'{section}.{key}'
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise ValueError(f'{name} harus bool, didapat {value!r}')
        elif isinstance(default, int):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f'{name} harus bilangan bulat, didapat {value!r}')
        elif isinstance(default, float):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f'{name} harus angka, didapat {value!r}')
            value = float(value)
        elif isinstance(default, str):
            if not isinstance(value, str):
                raise ValueError(f'{name} harus string, didapat {value!r}')
        out[key] = value
    return out
