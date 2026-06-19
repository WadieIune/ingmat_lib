%% DEMO_PVI_MULTIPASO
clear; clc; close all;
f = @(t,y) (1-2*t).*y;
yexact = @(t) exp(1/4 - (1/2 - t).^2);
a=0; b=3; y0=1; N=64;
[t2,y2] = adams_bashforth(f,a,b,y0,N,2);
[t4,y4] = adams_bashforth(f,a,b,y0,N,4);
[tpc,ypc] = abm_predictor_corrector(f,a,b,y0,N,4);
[tam,yam] = adams_moulton4(f,@(t,y) 1-2*t,a,b,y0,N,1e-10,20);
fprintf('AB2 error %.3e\n', max(abs(yexact(t2)-y2)));
fprintf('AB4 error %.3e\n', max(abs(yexact(t4)-y4)));
fprintf('ABM4 error %.3e\n', max(abs(yexact(tpc)-ypc)));
fprintf('AM4 error %.3e\n', max(abs(yexact(tam)-yam)));
plot(t2,y2,t4,y4,tpc,ypc,tam,yam,t2,yexact(t2),'k--'); grid on;
legend('AB2','AB4','ABM4','AM4','exacta');
