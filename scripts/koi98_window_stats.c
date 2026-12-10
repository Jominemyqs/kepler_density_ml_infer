/* Exact sufficient moments for the interpolated, exposure-integrated mean.
   The caller supplies precomputed moments for unity continuum. */
void window_update(int n, const int *event, const int *index,
                   const double *alpha, const double *phase,
                   const double *weight, const double *centered_flux,
                   const double *grid_deficit, double *moments) {
    for (int i=0; i<n; ++i) {
        int j=index[i];
        double delta=grid_deficit[j]+alpha[i]*(grid_deficit[j+1]-grid_deficit[j]);
        if (delta==0.) continue;
        double *row=moments+18*event[i];
        double u=phase[i], y=centered_flux[i], wd=weight[i]*delta;
        double gram=wd*(2.+delta), rhs=wd*(y-1.-delta), cross=wd*(1.+delta);
        double power=1.;
        for (int k=0; k<4; ++k) {
            row[k]+=gram*power; row[7+k]+=rhs*power; row[11+k]+=cross*power;
            power*=u;
        }
        for (int k=4; k<7; ++k) {row[k]+=gram*power; power*=u;}
        row[15]+=wd*(delta-2.*y);
        row[16]+=wd*(y-delta);
        row[17]+=wd*delta;
    }
}
