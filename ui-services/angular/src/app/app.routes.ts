import { Routes } from '@angular/router';

export const routes: Routes = [
  { path: '', pathMatch: 'full', redirectTo: 'live' },
  {
    path: 'live',
    loadComponent: () =>
      import('./features/live-monitoring/live-monitoring').then((m) => m.LiveMonitoring),
  },
  {
    path: 'events',
    loadComponent: () => import('./features/event-log/event-log').then((m) => m.EventLog),
  },
  {
    path: 'settings/zone',
    loadComponent: () =>
      import('./features/zone-settings/zone-settings').then((m) => m.ZoneSettings),
  },
  { path: '**', redirectTo: 'live' },
];
