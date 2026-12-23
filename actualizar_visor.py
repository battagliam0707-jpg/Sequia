import cdsapi

# ==========================================
# 2. CONEXIÓN A COPERNICUS CDS (ECMWF SEAS5)
# ==========================================
print("Descargando ECMWF SEAS5 desde Copernicus CDS...")
ahora_utc = datetime.now(timezone.utc)
anio_emision = ahora_utc.year
mes_emision = ahora_utc.month
fecha_emision_str = f"{anio_emision}-{mes_emision:02d}-01"

c_cds = cdsapi.Client()

# 1. Pronóstico actual (6 meses hacia adelante desde el mes en curso)
c_cds.retrieve(
    "seasonal-monthly-single-levels",
    {
        "originating_centre": "ecmwf",
        "system": "51",
        "variable": "total_precipitation",
        "product_type": "ensemble_mean",
        "year": str(anio_emision),
        "month": f"{mes_emision:02d}",
        "leadtime_month": ["1", "2", "3", "4", "5", "6"],
        "data_format": "netcdf",
        "area": [15, -85, -60, -30],  # Norte, Oeste, Sur, Este
    },
    "seas5_forecast.nc",
)

# 2. Climatología / Hindcast del mismo mes (referencia histórica 1993-2016)
c_cds.retrieve(
    "seasonal-monthly-single-levels",
    {
        "originating_centre": "ecmwf",
        "system": "51",
        "variable": "total_precipitation",
        "product_type": "ensemble_mean",
        "year": [str(y) for y in range(1993, 2017)],
        "month": f"{mes_emision:02d}",
        "leadtime_month": ["1", "2", "3", "4", "5", "6"],
        "data_format": "netcdf",
        "area": [15, -85, -60, -30],
    },
    "seas5_hindcast.nc",
)

ds_fc = xr.open_dataset("seas5_forecast.nc")
ds_hc = xr.open_dataset("seas5_hindcast.nc")

var_fc = "tprate" if "tprate" in ds_fc.data_vars else list(ds_fc.data_vars)[0]
var_hc = "tprate" if "tprate" in ds_hc.data_vars else list(ds_hc.data_vars)[0]

da_fc = preparar_sudamerica(ds_fc[var_fc])
da_hc = preparar_sudamerica(ds_hc[var_hc])

fc_6m = da_fc.mean(dim=[d for d in da_fc.dims if d not in ["x", "y"]], skipna=True).compute()
hc_6m = da_hc.mean(dim=[d for d in da_hc.dims if d not in ["x", "y"]], skipna=True).compute()
hc_6m = hc_6m.interp_like(fc_6m, method="nearest")
