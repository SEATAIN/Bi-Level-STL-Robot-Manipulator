#include <mujoco/mujoco.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static void snapshot(const mjModel* m, const mjData* d, int site, int body, int payload, int table, const int* fingers, const int* moving, double margin, double finger_table_margin, double* o) {
  memcpy(o,d->qpos,m->nq*sizeof(double));o+=m->nq;
  memcpy(o,d->qvel,m->nv*sizeof(double));o+=m->nv;
  memcpy(o,d->site_xpos+3*site,3*sizeof(double));o+=3;
  memcpy(o,d->site_xmat+9*site,9*sizeof(double));o+=9;
  memcpy(o,d->xpos+3*body,3*sizeof(double));o+=3;
  memcpy(o,d->xmat+9*body,9*sizeof(double));o+=9;
  o[0]=o[1]=o[2]=0.;o[3]=__builtin_inf();
  for(int k=0;k<d->ncon;++k) {
    const mjContact* c=d->contact+k;
    int a=c->geom[0],b=c->geom[1];
    int other=a==payload?b:b==payload?a:-1;
    if(other==table) {if(c->dist<=0.0005)o[2]=1.;continue;}
    if(other>=0 && fingers[other]>=0) {
      if(c->dist<=0) {double f[6];mj_contactForce(m,d,k,f);if(f[0]>0)o[fingers[other]]+=f[0];}
      continue;
    }
    if(moving[a] || moving[b]) {double pair_margin=((a==table && fingers[b]>=0)||(b==table && fingers[a]>=0))?finger_table_margin:margin;double clearance=c->dist-pair_margin;if(clearance<o[3])o[3]=clearance;}
  }
}

void feedback_batch(const mjModel* m, const uintptr_t* addresses, const double* states, const double* controls, int count, int size, int state_spec, int threads, int site, int body, int payload, int table, const int* fingers, const int* moving, double margin, double finger_table_margin, double* output) {
  int stride=m->nq+m->nv+28;
  #pragma omp parallel for num_threads(threads)
  for(int i=0;i<count;++i) {
    mjData* d=(mjData*)addresses[i];
    mj_setState(m,d,states+(size_t)i*size,state_spec);
    memcpy(d->ctrl,controls+(size_t)i*m->nu,m->nu*sizeof(double));
    mj_forward(m,d);
    snapshot(m,d,site,body,payload,table,fingers,moving,margin,finger_table_margin,output+(size_t)i*stride);
  }
}


/* Reuse current-position/velocity quantities after the retained post-step
 * mj_forward. The first tick still refreshes any externally changed state.
 * Other models and callbacks retain the complete original stepping path. */
static int can_reuse_native_forward(const mjModel* m) {
  return m->opt.integrator == mjINT_IMPLICITFAST && m->opt.enableflags == 0 &&
         m->nsensor == 0 && m->nplugin == 0 && m->na == 0 &&
         !mjcb_control && !mjcb_passive && !mjcb_sensor && !mjcb_contactfilter &&
         !mjcb_act_dyn && !mjcb_act_gain && !mjcb_act_bias;
}
static int native_state_valid(const mjModel* m, const mjData* d) {
  for(int j=0;j<m->nq;++j) if(mju_isBad(d->qpos[j])) return 0;
  for(int j=0;j<m->nv;++j) if(mju_isBad(d->qvel[j])) return 0;
  return 1;
}

void advance_batch(const mjModel* m, const uintptr_t* addresses, const double* controls, int count, int substeps, int threads, int site, int body, int payload, int table, const int* fingers, const int* moving, double margin, double finger_table_margin, double* output) {
  int stride=m->nq+m->nv+28;
  int reuse=can_reuse_native_forward(m);
  #pragma omp parallel for num_threads(threads) schedule(dynamic,1)
  for(int i=0;i<count;++i) {
    mjData* d=(mjData*)addresses[i];
    for(int k=0;k<substeps;++k) {
      memcpy(d->ctrl,controls+((size_t)i*substeps+k)*m->nu,m->nu*sizeof(double));
      if(k && reuse && native_state_valid(m,d)) mj_step2(m,d);
      else mj_step(m,d);
      mj_forward(m,d);
      snapshot(m,d,site,body,payload,table,fingers,moving,margin,finger_table_margin,output+((size_t)i*substeps+k)*stride);
    }
  }
}

/* Exact planar support of the unchanged rigid hand/finger convex hulls.
 * Evaluate every requested physical substep without allocating transformed
 * vertex clouds. This function neither reads nor modifies MuJoCo data. */
void tool_plane_support(const double* tcp, const double* rotations, const double* openings,
                        const double* base, const double* directions, int count, int vertices,
                        const double* low, const double* high, double margin, int threads,
                        double* output) {
  #pragma omp parallel for num_threads(threads)
  for(int i=0;i<count;++i) {
    const double* r=rotations+(size_t)i*9;
    const double* t=tcp+(size_t)i*3;
    const double* f=openings+(size_t)i*2;
    double minimum=INFINITY;
    for(int j=0;j<vertices;++j) {
      double local[3];
      for(int k=0;k<3;++k)
        local[k]=base[3*j+k]+(directions[6*j+k]*f[0]+directions[6*j+3+k]*f[1]);
      for(int axis=0;axis<2;++axis) {
        double world=(r[3*axis]*local[0]+r[3*axis+1]*local[1]+r[3*axis+2]*local[2])+t[axis];
        double gap=fmin(world-low[axis],high[axis]-world)-margin;
        minimum=fmin(minimum,gap);
      }
    }
    output[i]=minimum;
  }
}

/* Serial diagnostic/evaluation path: retain the original mj_step +
 * mj_forward at every substep and record every forbidden near contact. */
int advance_one_detailed(const mjModel* m, mjData* d, const double* controls,
    int substeps, int site, int body, int payload, int table,
    const int* fingers, const int* moving, double margin, double finger_table_margin,
    double* output, double* contacts, int capacity) {
  int stride=m->nq+m->nv+28, count=0;
  for(int k=0;k<substeps;++k) {
    memcpy(d->ctrl,controls+(size_t)k*m->nu,m->nu*sizeof(double));
    mj_step(m,d);
    mj_forward(m,d);
    snapshot(m,d,site,body,payload,table,fingers,moving,margin,finger_table_margin,output+(size_t)k*stride);
    for(int j=0;j<d->ncon;++j) {
      const mjContact* c=d->contact+j;
      int a=c->geom[0], b=c->geom[1];
      int other=a==payload?b:b==payload?a:-1;
      if(other==table || (other>=0 && fingers[other]>=0))continue;
      double pair_margin=((a==table && fingers[b]>=0)||(b==table && fingers[a]>=0))?finger_table_margin:margin;
      if((moving[a] || moving[b]) && c->dist-pair_margin < -1e-8) {
        if(count<capacity) {
          double* row=contacts+(size_t)count*4;
          row[0]=k;row[1]=a;row[2]=b;row[3]=c->dist;
        }
        ++count;
      }
    }
  }
  return count;
}

/* Original world-axis dual-OBB SAT in double precision. Transform inputs
 * are identical to NativeEnvelopes' independent NumPy oracle. */
void envelope_gaps(int count, const int* pairs, const int* planes,
    const double* centers, const double* rotations, const double* halves,
    const double* geom_positions, const double* first_rotations, double* out) {
  for(int pair=0;pair<count;++pair) {
    int a=pairs[2*pair],b=pairs[2*pair+1];
    double best=-INFINITY;
    if(planes[a] || planes[b]) {
      int plane=planes[a]?a:b,box=planes[a]?b:a;
      double n[3];for(int j=0;j<3;++j)n[j]=first_rotations[9*plane+3*j+2];
      for(int v=0;v<2;++v) {
        const double* center=centers+6*box+3*v;
        const double* r=rotations+18*box+9*v;
        const double* half=halves+6*box+3*v;
        double height=0.,support=0.;
        for(int j=0;j<3;++j)height+=(center[j]-geom_positions[3*plane+j])*n[j];
        for(int j=0;j<3;++j) {
          double projection=0.;for(int k=0;k<3;++k)projection+=r[3*k+j]*n[k];
          support+=fabs(projection)*half[j];
        }
        double gap=height-support;if(gap>best)best=gap;
      }
    } else for(int va=0;va<2;++va)for(int vb=0;vb<2;++vb) {
      const double* ra=rotations+18*a+9*va;
      const double* rb=rotations+18*b+9*vb;
      const double* ha=halves+6*a+3*va;
      const double* hb=halves+6*b+3*vb;
      double axes[15][3],delta[3];
      for(int j=0;j<3;++j) {
        delta[j]=centers[6*b+3*vb+j]-centers[6*a+3*va+j];
        for(int k=0;k<3;++k) {axes[k][j]=ra[3*j+k];axes[k+3][j]=rb[3*j+k];}
      }
      for(int i=0;i<3;++i)for(int j=0;j<3;++j) {
        double* axis=axes[6+3*i+j];
        axis[0]=axes[i][1]*axes[j+3][2]-axes[i][2]*axes[j+3][1];
        axis[1]=axes[i][2]*axes[j+3][0]-axes[i][0]*axes[j+3][2];
        axis[2]=axes[i][0]*axes[j+3][1]-axes[i][1]*axes[j+3][0];
      }
      for(int axis=0;axis<15;++axis) {
        double* v=axes[axis];double norm=sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
        if(norm<=1e-6)continue;
        for(int j=0;j<3;++j)v[j]/=norm;
        double d=0.,sa=0.,sb=0.;for(int j=0;j<3;++j)d+=v[j]*delta[j];
        for(int j=0;j<3;++j) {
          double pa=0.,pb=0.;
          for(int k=0;k<3;++k) {pa+=v[k]*ra[3*k+j];pb+=v[k]*rb[3*k+j];}
          sa+=fabs(pa)*ha[j];sb+=fabs(pb)*hb[j];
        }
        double gap=(fabs(d)-sa)-sb;if(gap>best)best=gap;
      }
    }
    out[pair]=best;
  }
}
