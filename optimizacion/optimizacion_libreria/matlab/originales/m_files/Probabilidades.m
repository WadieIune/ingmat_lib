function [taoxn,taoxn_acum,Pxy,Pxy_acum] = Probabilidades(indices,taoxn,visibilidad)
    taoxn_acum = 0;   
    
    % Funciones que permite el calculo la probabilidades individuales y
    % acumuladas las cuales son necesarias para la obtencion de los caminos
    for i=1:length(indices)
       taoxn(indices(i)) = taoxn(indices(i)) * visibilidad(indices(i));
       taoxn_acum = taoxn_acum + taoxn(indices(i));
    end
    for i=1:length(indices)
       Pxy(i) = taoxn(indices(i)) / taoxn_acum;
       if i == 1
            Pxy_acum(i) = Pxy(i) ;
       else
            Pxy_acum(i) = Pxy_acum(i-1) + Pxy(i);
       end
      
       
    end
end