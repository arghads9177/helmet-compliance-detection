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
  { path: '**', redirectTo: 'live' },
];
