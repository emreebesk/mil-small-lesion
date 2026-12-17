from .abmil import ABMIL, ABMILSum


def build_model(name: str, dim_in: int, n_classes: int = 4, topk: int = 6,
                mean_mix: bool = True, fix_einsum: bool = False, ka_scale: bool = False, self_gate: bool = False,
                chunk: int = 0, pool: str = "attn"):
    if name == "abmil":
        return ABMIL(dim_in, n_classes)
    if name == "abmil_sig":
        return ABMILSum(dim_in, n_classes)
    if name == "wikg":
        from .wikg_official import WiKG
        return WiKG(dim_in=dim_in, n_classes=n_classes, topk=topk, pool=pool)
    if name == "wikg_var":
        from .wikg_variants import WiKGVariant
        return WiKGVariant(dim_in=dim_in, n_classes=n_classes, topk=topk,
                           mean_mix=mean_mix, fix_einsum=fix_einsum, ka_scale=ka_scale, self_gate=self_gate,
                           chunk=chunk, pool=pool)
    if name in ("sizemil_s", "sizemil_g"):
        from .size_mil import SizeMIL
        return SizeMIL(dim_in, n_classes, variant="count" if name == "sizemil_s" else "geo")
    raise ValueError(f"Bilinmeyen model: {name}")
