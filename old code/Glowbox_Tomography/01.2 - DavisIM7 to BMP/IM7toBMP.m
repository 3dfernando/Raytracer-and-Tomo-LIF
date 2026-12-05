clear; clc; close all


FramesToSave=[1 2 3 4];
SavePattern='Render_Camera_<Camera>_F<Frame>.bmp';
i=0;

for frame=1:1:1000
    FileOpen=strrep('B<Frame>.im7','<Frame>',num2str(frame, '%05d'));
    I=readimx(FileOpen);

    i=i+1; %sequential
    %i=frame; %use frame number

    for cam=1:length(FramesToSave)
        Img=double(I.Frames{FramesToSave(cam)}.Components{1}.Planes{1}');
    
        %figure; hist(Img(:),1000)
        %imagesc(Img)
        maxVal=prctile(Img(:),99.9);
    
        Img=Img/maxVal;
        Img(Img>1)=1;
    
        Img=uint8(Img*255);
    
        FileSave=strrep(SavePattern,'<Camera>',num2str(cam-1));
        FileSave=strrep(FileSave,'<Frame>',num2str(i-1));
        imwrite(Img,FileSave);
    
    end
    disp(frame);

end


