// Angular environment files are resolved at build time, unlike the Python services'
// pydantic-settings .env loading. This mirrors ui-services/config/.env's API_BASE_URL by
// hand for this POC (single deployment target, no dev/prod split needed yet).
export const environment = {
  apiBaseUrl: 'http://localhost:8000',
};
