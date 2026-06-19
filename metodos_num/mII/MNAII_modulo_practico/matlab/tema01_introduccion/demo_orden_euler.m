%DEMO_ORDEN_EULER Order check for Euler on y'=-y, y(0)=1.
exacta = exp(-1);
Ns = 10*2.^(0:5);
aprox = zeros(size(Ns));
for k = 1:length(Ns)
    [~,Y] = euler_vector(@(t,y)-y,0,1,1,Ns(k));
    aprox(k) = Y(end);
end
orden = orden_aproximado(aprox);
disp(table(Ns(:),aprox(:),abs(aprox(:)-exacta),'VariableNames',{'N','aprox','error'}))
disp('Orden aproximado:')
disp(orden)
