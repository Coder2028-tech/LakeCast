import earthaccess, requests

auth = earthaccess.login(strategy="interactive")
token = earthaccess.get_edl_token()['access_token']

params = {
    "data": "NLDAS_FORA0125_H_2_0_Rainf",
    "location": "[40.94,-74.64]",
    "time": "2020-06-01T00:00:00/2020-06-03T00:00:00",
}
r = requests.get("https://api.giovanni.earthdata.nasa.gov/timeseries",
                 headers={"Authorization": f"Bearer {token}"},
                 params=params)
print("status:", r.status_code)
print(r.text[:1500])