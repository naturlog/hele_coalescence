cd(@__DIR__)
include("hele_faster.jl"), include("hele_linsys.jl")
using .hele,  .hele_fast , Plots, JLD2, BenchmarkTools, CurveFit



r0 = 1e-4; #initial value of r0
x0,y0=hele_fast.hopper_init(r0); #generate the initial shape using Hopper's map
κ,nx,ny= hele.curv_normal(x0,y0); #generature the curvature and normal vectors
x0,y0 = hele.regrid(x0,y0,κ) #regrid
state0 = hele_fast.state(x0,y0,0.0,0.0); #initial state
data = [state0];
dt=1e-12*rb^2; #initial time step - it will be adapted by the code
res=1e-3; #resolution/ accuracy (lower = better but slower)


#run 5 chunks each containing 100 steps at accuracy res
@time dt = hele_fast.chunk!(data,5,100,dt,res) #must output dt for adaptive time stepping

#in general this needs to run many times. For small initial rb there needs to be an enormous amount of time steps 

#see how much r_0 has increased from the initial value
data[end].x[1]/data[1].x[1], length(data[end].x)



#plot the tip region and the entire drop
hele_fast.tip_plot(data[end].x,data[end].y)
hele.drop_plot(data[end].x,data[end].y)

#save the data as a JLD2
#@save "coal_data.JLD2" data

#make an animation
anim = @animate for i in 1:length(data)
    hele.drop_plot(data[i].x,data[i].y)
    end 
gif(anim, "coalesce.gif", fps=12)

