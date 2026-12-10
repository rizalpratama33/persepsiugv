"""
Pembacaan parameter tahap dari dict YAML (``roi.*``, ``self_filter.*``, ``ground.*``, ...).

Kunci yang tidak dikenal ditolak (ValueError), sehingga salah ketik di YAML membuat
node berhenti saat start dengan pesan jelas, bukan diam-diam memakai default.
Tipe mengikuti tipe nilai default: bool, int, float, str, atau list int/float.
"""
import array
from typing import Any, Dict


def _check_scalar(name: str, value: Any, default: Any) -> Any:
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f'{name} harus bool, didapat {value!r}')
        return value
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f'{name} harus bilangan bulat, didapat {value!r}')
        return int(value)
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f'{name} harus angka, didapat {value!r}')
        return float(value)
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ValueError(f'{name} harus string, didapat {value!r}')
        return value
    raise TypeError(f'tipe default {name} tidak didukung: {type(default).__name__}')


def read_params(section: str, params: Dict[str, Any],
                defaults: Dict[str, Any]) -> Dict[str, Any]:
    """
    Gabungkan params dengan defaults dan periksa tipenya.

    Input
        section  : nama blok YAML, untuk pesan error (mis. 'roi').
        params   : dict dari YAML (boleh kosong). Nilai list boleh berupa list,
                   tuple, atau array.array (bentuk nilai array parameter rclpy).
        defaults : dict {nama: nilai default}; list default menentukan tipe elemen.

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
        if isinstance(default, list):
            if not isinstance(value, (list, tuple, array.array)):
                raise ValueError(f'{name} harus list, didapat {value!r}')
            out[key] = [_check_scalar(f'{name}[{i}]', v, default[0])
                        for i, v in enumerate(value)]
        else:
            out[key] = _check_scalar(name, value, default)
    return out
