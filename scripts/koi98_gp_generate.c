/* Sample the stationary state at the observed times, including across gaps. */
#include <math.h>
void gp_draw(int n,int kernel,double amp,double tau,const int *group,const double *gap,
             const double *normal,double *out){
    double y=0,dy=0;
    for(int i=0;i<n;i++){
        double z=normal[2*i],v=normal[2*i+1];
        if(i==0 || group[i]!=group[i-1]){
            y=amp*z; dy=amp*v;
        }else{
            double x=(kernel==2?sqrt(3.):1.)*gap[i]/tau,a=exp(-x);
            if(kernel==1)y=a*y+amp*sqrt(-expm1(-2*x))*z;
            else{
                double f=a*(1+x),g=a*x,h=-g,l=a*(1-x);
                double q=sqrt(fmax(0,1-f*f-g*g));
                double c=q>0?-(f*h+g*l)/q:0;
                double s=sqrt(fmax(0,1-h*h-l*l-c*c));
                double next=f*y+g*dy+amp*q*z;
                dy=h*y+l*dy+amp*(c*z+s*v);y=next;
            }
        }
        out[i]=y;
    }
}

