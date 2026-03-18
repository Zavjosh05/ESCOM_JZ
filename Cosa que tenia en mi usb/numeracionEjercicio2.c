#include <stdio.h>



void main(){
	int matriz[10][10];
	int i,j, n=0, m=0, k=2;
	int cont =1;
	for(i=0; i<10;i++){
		for(j=0; j<10; j++){
			matriz[i][j]=' ';
		}
		
	}
	
	for(i=0+n; i<10;i++){
		for(j=0; j<10; j++){
			matriz[i][j]=cont;						
			cont= cont+k;
			k=k+1;
			n=n+2;			
		}	
	}
	n=0, m=0, k=3;
	cont =2;
	for(i=1; i<10;i++){
		for(j=0; j<10; j++){
			matriz[i][j]=cont;						
			cont= cont+k;
			k=k+1;
					
		}	
	}
	
	n=0, m=0, k=4;
	cont =4;
	for(i=2; i<10;i++){
		for(j=0; j<10; j++){
			matriz[i][j]=cont;						
			cont= cont+k;
			k=k+1;
					
		}	
	}
	
	n=0, m=0, k=5;
	cont =7;
	for(i=3; i<10;i++){
		for(j=0; j<10; j++){
			matriz[i][j]=cont;						
			cont= cont+k;
			k=k+1;
					
		}	
	}
	
	n=0, m=0, k=6;
	cont =11;
	for(i=4; i<10;i++){
		for(j=0; j<10; j++){
			matriz[i][j]=cont;						
			cont= cont+k;
			k=k+1;
					
		}	
	}
	
		n=0, m=0, k=6;
	cont =16;
	for(i=5; i<10;i++){
		for(j=0; j<10; j++){
			matriz[i][j]=cont;						
			cont= cont+k;
			k=k+1;
					
		}	
	}
	
		n=0, m=0, k=6;
	cont =22;
	for(i=6; i<10;i++){
		for(j=0; j<10; j++){
			matriz[i][j]=cont;						
			cont= cont+k;
			k=k+1;
					
		}	
	}
	
		n=0, m=0, k=6;
	cont =29;
	for(i=7; i<10;i++){
		for(j=0; j<10; j++){
			matriz[i][j]=cont;						
			cont= cont+k;
			k=k+1;
					
		}	
	}
	
		n=0, m=0, k=6;
	cont =37;
	for(i=8; i<10;i++){
		for(j=0; j<10; j++){
			matriz[i][j]=cont;						
			cont= cont+k;
			k=k+1;
					
		}	
	}
	
		n=0, m=0, k=6;
	cont =46;
	for(i=9; i<10;i++){
		for(j=0; j<10; j++){
			matriz[i][j]=cont;						
			cont= cont+k;
			k=k+1;
					
		}	
	}
	
	
	
	for(i=0; i<10; i++){
		for(j=0; j<10; j++){
			printf("%3d", matriz[i][j]);
		}
		printf("\n");
	}
	

}



